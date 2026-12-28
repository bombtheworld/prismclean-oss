"""
Pure-Python/NumPy adversarial unit & contract test suite for PrismClean-FrameGuard v2.0.

Covers every P0 alignment, anti-phase, historical clipping, factorized trimming,
anti-leakage, shortcut-audit, and evaluation invariant WITHOUT requiring PyTorch
or GPU locally.
"""

from __future__ import annotations

import ast
import json
import math
import os
import unittest
from pathlib import Path
import numpy as np

from prismclean.frameguard.boundaries import (
    calibrate_risk_controlled_thresholds,
    decode_vocal_boundaries,
)
from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    PHYSICS_HOP,
    PHYSICS_SR,
    PHYSICS_WIN,
    TARGET_NAMES,
    WAVLM_CONV_RF,
    WAVLM_CONV_STRIDE,
    WAVLM_SR,
    canonical_num_frames,
    frame_index_to_sample_span,
    frames_to_sample_bounds,
    physics_padding_for_frames,
    select_robust_mono_channel,
    wavlm_padding_for_frames,
)
from prismclean.frameguard.features import (
    PHYSICS_FEATURE_DIM,
    PHYSICS_FEATURE_NAMES,
    extract_physics_features,
    linear_resample_stereo,
)
from training.frameguard.corruptions import (
    apply_post_bandwidth_counterfactual,
    synthesize_training_example,
)
from training.frameguard.eval_baselines import evaluate_pilot_go_nogo, predict_v1_1_dsp_50hz
from training.frameguard.metrics import (
    compute_average_precision,
    evaluate_boundary_preservation,
    evaluate_multitask_frames,
    paired_cluster_bootstrap_diff,
    paired_cluster_bootstrap_pooled_defect_f1_diff,
)
from training.frameguard.models import prepare_dual_stream_inputs
from training.frameguard.prepare_pilot_data import stratified_round_robin_cap
from training.frameguard.run_pilot_eval import _align_separated_to_reference
from training.frameguard.silver_labels import (
    fuse_ctc_and_acoustic_activity,
    generate_clean_acoustic_activity,
    viterbi_ctc_forced_align,
)
from training.frameguard.splits import (
    assign_grouped_splits,
    filter_musan_librivox_speech,
    run_metadata_shortcut_audit,
    verify_zero_group_leakage,
)
from training.frameguard.train_pilot import ResumableBatchSampler


def _synth_clean_vocal(sr: int = 24000, dur_sec: float = 2.0, f0: float = 220.0) -> np.ndarray:
    """Clean gliding harmonic vocal phrase with gentle envelope."""
    n = int(round(sr * dur_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    phase = 2.0 * math.pi * (f0 * t + 12.0 * np.sin(2.0 * math.pi * 2.5 * t) / (2.0 * math.pi * 2.5))
    sig = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
        + 0.05 * np.sin(4.0 * phase)
    )
    env = np.ones(n, dtype=np.float64)
    fade = int(0.05 * sr)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    mono = (0.35 * sig * env).astype(np.float32)
    return np.stack([mono, mono], axis=1)


class TestFrameGuardContractAndAlignment(unittest.TestCase):
    def test_wavlm_exact_frame_counts_edge_lengths(self):
        """
        Verify canonical 50 Hz frame counts and WavLM CNN output lengths
        T = floor((N_pad - 400)/320) + 1 across tricky edge lengths at 16 kHz.
        """
        for n_16k in (1, 10, 319, 320, 399, 400, 401, 16000, 16001, 32000, 80000):
            T = canonical_num_frames(n_16k, WAVLM_SR)
            lpad, rpad = wavlm_padding_for_frames(n_16k, T)
            n_pad = n_16k + lpad + rpad
            t_wavlm = (n_pad - WAVLM_CONV_RF) // WAVLM_CONV_STRIDE + 1
            self.assertEqual(t_wavlm, T, f"Mismatch for n_16k={n_16k}: T={T}, t_wavlm={t_wavlm}")

        # Specifically check 1.0 s = 16000 samples gives exactly 50 frames (fixing unpadded 49 off-by-one!)
        self.assertEqual(canonical_num_frames(16000, 16000), 50)
        self.assertEqual(wavlm_padding_for_frames(16000, 50), (40, 40))

    def test_cross_samplerate_dual_stream_exact_alignment(self):
        """44.1 kHz, 48 kHz, 24 kHz, and 16 kHz inputs all yield identical canonical T across both streams."""
        for sr in (16000, 24000, 44100, 48000):
            for dur in (0.015, 0.5, 1.0, 1.007, 3.333):
                n = max(1, int(round(sr * dur)))
                stereo = np.zeros((n, 2), dtype=np.float32)
                prep = prepare_dual_stream_inputs(stereo, sr)
                T = prep["num_frames"]
                self.assertEqual(prep["physics"].shape, (T, PHYSICS_FEATURE_DIM))
                t_wavlm = (len(prep["wav16_padded"]) - WAVLM_CONV_RF) // WAVLM_CONV_STRIDE + 1
                self.assertEqual(t_wavlm, T, f"Stream length mismatch at sr={sr}, dur={dur}")

    def test_impulse_alignment_at_zero_20ms_and_final_sample(self):
        """
        Impulses placed at t=0, bin centers, t=20ms exact boundary, and final sample
        must satisfy exact canonical 20ms bin alignment across BOTH 16 kHz WavLM
        padding and 24 kHz physics windows.
        """
        sr = 24000
        n = 24000  # 1.0 s -> 50 bins
        # 1. Interior / edge bins strictly owned by a single bin
        for imp_samp, expected_bin in ((0, 0), (720, 1), (480 * 10 + 240, 10), (n - 1, 49)):
            stereo = np.zeros((n, 2), dtype=np.float32)
            stereo[imp_samp, :] = 0.9
            feats = extract_physics_features(stereo, sr)
            self.assertEqual(int(np.argmax(feats[:, 6])), expected_bin)
            self.assertEqual(int(np.argmax(feats[:, 1])), expected_bin)

            prep = prepare_dual_stream_inputs(stereo, sr)
            w16 = prep["wav16_padded"]
            best_wavlm_bin = max(
                range(50),
                key=lambda i: float(np.max(np.abs(w16[i * 320 : i * 320 + 400]))),
            )
            self.assertEqual(best_wavlm_bin, expected_bin)

        # 2. Exact 20.0 ms boundary (sample 480 = midpoint between bin 0 center 10ms & bin 1 center 30ms):
        #    non-overlapping native bin [20i, 20(i+1)) assigns sample 480 strictly to bin 1,
        #    while symmetric 25ms centered windows give identical RMS to bin 0 and bin 1!
        stereo_b = np.zeros((n, 2), dtype=np.float32)
        stereo_b[480, :] = 0.9
        feats_b = extract_physics_features(stereo_b, sr)
        self.assertEqual(int(np.argmax(feats_b[:, 6])), 1)
        self.assertAlmostEqual(float(feats_b[0, 1]), float(feats_b[1, 1]), places=4)
        self.assertGreater(float(feats_b[1, 1]), float(feats_b[2, 1]) + 20.0)

    def test_anti_phase_stereo_robust_mono_fallback(self):
        """When R == -L, Mid collapses to 0; WavLM stream MUST fall back to active channel while physics catches anti-phase."""
        clean = _synth_clean_vocal(24000, 1.0)
        anti_phase = np.stack([clean[:, 0], -clean[:, 0]], axis=1)

        sel = select_robust_mono_channel(anti_phase)
        self.assertTrue(sel.mid_cancellation_detected)
        self.assertIn("anti_phase_fallback", sel.policy)
        self.assertGreater(float(np.sqrt(np.mean(sel.mono ** 2))), 0.05)

        feats = extract_physics_features(anti_phase, 24000)
        mid_region = feats[10:40]
        # Stereo physics must detect L/R corr ~= -1.0 and huge log_side_mid_ratio,
        # while max_ch_rms_db remains loud (not silent!)
        self.assertLess(float(np.median(mid_region[:, 4])), -0.95)
        self.assertGreater(float(np.median(mid_region[:, 3])), 2.0)
        self.assertGreater(float(np.median(mid_region[:, 1])), -25.0)

        prep = prepare_dual_stream_inputs(anti_phase, 24000)
        self.assertTrue(prep["mid_cancellation_detected"])
        self.assertGreater(float(np.sqrt(np.mean(prep["wav16_padded"] ** 2))), 0.05)


class TestPhysicsHardCases(unittest.TestCase):
    def test_pre_attenuated_historical_clipping_detected_without_flagging_80hz_bass_sine(self):
        """
        y = 0.3 * clip(x, -0.6, 0.6) has max peak = 0.18 (0% hard clip >= 0.995),
        yet flat_top_plateau_frac MUST catch it, while an 80 Hz clean bass sine at
        48 kHz MUST NOT falsely trigger flat-top clipping!
        """
        for sr in (24000, 48000):
            # 1. Pre-attenuated historical flat-top clipping
            clean = _synth_clean_vocal(sr, 1.0, f0=220.0)
            driven = clean * (3.5 / float(np.max(np.abs(clean))))
            hist_clip = 0.30 * np.clip(driven, -0.6, 0.6)  # max abs is ONLY 0.18!
            feats_clip = extract_physics_features(hist_clip, sr)
            self.assertEqual(float(np.max(feats_clip[:, 8])), 0.0)  # hard clip blind
            self.assertGreater(
                float(np.median(feats_clip[10:40, 9])),
                0.08,
                f"Historical flat-top clipping missed at sr={sr}",
            )

            # 2. Hard negative: pure 80 Hz deep bass singing sine wave
            t = np.arange(sr, dtype=np.float64) / float(sr)
            bass = (0.45 * np.sin(2.0 * math.pi * 80.0 * t)).astype(np.float32)
            bass_stereo = np.stack([bass, bass], axis=1)
            feats_bass = extract_physics_features(bass_stereo, sr)
            self.assertLess(
                float(np.max(feats_bass[:, 9])),
                0.01,
                f"80 Hz bass sine falsely flagged as flat-top clipping at sr={sr}",
            )

    def test_16khz_upsample_does_not_invent_highband_energy(self):
        """Band-limited FFT resampling of a 16 kHz clip to 24 kHz must keep >8 kHz ratio ~0."""
        clean16 = _synth_clean_vocal(16000, 1.0)
        rng = np.random.default_rng(7)
        noisy16 = clean16 + 0.05 * rng.standard_normal(clean16.shape).astype(np.float32)
        feats = extract_physics_features(noisy16, 16000)
        self.assertLess(float(np.median(feats[:, 14])), 0.01)


class TestFactorizedTrimmingSafety(unittest.TestCase):
    def test_trimming_uses_p_vocal_preserving_clipped_vocal_and_weak_onset(self):
        """
        Scenario from Codex P0 review:
          - 0.0-0.4s (frames 0..19): leading hiss (p_vocal=0.05)
          - 0.4-0.5s (frames 20..24): weak /s/ onset with hiss (p_vocal=0.35 -> above exit=0.25!)
          - 0.5-1.5s (frames 25..74): vocal phrase INCLUDING clipped vocal at frames 45..52 (p_vocal=0.92, p_clip=0.98)
          - 1.5-2.0s (frames 75..99): trailing instrumental residual (p_vocal=0.04)
        Hysteresis decoder on p_vocal MUST preserve frames 20..74 (weak /s/ + clipped peak),
        apply exact 60ms collar, and trim leading/trailing non-vocal edges reversibly.
        """
        sr = 44100
        n_samples = 2 * sr  # 2.0s -> 100 frames
        p_vocal = np.full(100, 0.04, dtype=np.float32)
        p_vocal[20:25] = 0.35   # weak onset consonant
        p_vocal[25:75] = 0.92   # vocal core (even though frames 45..52 are clipped!)

        dec = decode_vocal_boundaries(
            p_vocal,
            sr=sr,
            n_samples=n_samples,
            enter_thresh=0.50,
            exit_thresh=0.25,
            trim_pad_sec=0.06,
        )
        self.assertTrue(dec.has_vocal)
        self.assertTrue(dec.trimmed)
        # Bidirectional hysteresis captures weak onset frame 20 (0.40s) through frame 75 (1.50s)
        self.assertEqual(dec.detected_start_frame, 20)
        self.assertEqual(dec.detected_end_frame, 75)
        self.assertEqual(len(dec.spans_frames), 1)  # clipped vocal did NOT split the phrase!

        # Exact integer sample offset rollback invariants
        expected_det_s, expected_det_e = frames_to_sample_bounds(20, 75, sr, n_samples)
        self.assertEqual(dec.detected_start_samp, expected_det_s)
        self.assertEqual(dec.detected_end_samp, expected_det_e)
        pad_samp = int(round(0.06 * sr))
        self.assertEqual(dec.kept_start_samp, expected_det_s - pad_samp)
        self.assertEqual(dec.kept_end_samp, expected_det_e + pad_samp)
        self.assertEqual(dec.actual_trim_pad_head_samp, pad_samp)
        self.assertEqual(dec.actual_trim_pad_tail_samp, pad_samp)

    def test_risk_controlled_calibration_respects_epsilon_bound(self):
        """Calibrator selects thresholds achieving VocalLossRate <= 1% while removing dirty edges."""
        pvs, spans, durs = [], [], []
        for _ in range(15):
            pv = np.full(100, 0.05, dtype=np.float32)
            pv[20:23] = 0.32  # weak onset
            pv[23:78] = 0.90
            pv[78:80] = 0.28  # weak tail
            pvs.append(pv)
            spans.append((0.40, 1.60))
            durs.append(2.0)

        cal = calibrate_risk_controlled_thresholds(
            pvs, spans, durs, max_vocal_loss_rate=0.01, trim_pad_sec=0.06
        )
        self.assertTrue(cal.feasible)
        self.assertLessEqual(cal.achieved_vocal_loss_rate, 0.01)
        self.assertGreater(cal.achieved_contamination_removed_rate, 0.70)


class TestSplitsShortcutAuditAndCorruptions(unittest.TestCase):
    def test_grouped_splits_zero_leakage_and_librivox_guard(self):
        recs = [
            {"id": f"u_{spk}_{i}", "speaker_id": f"spk_{spk}", "book_id": f"book_{spk}_1"}
            for spk in range(12)
            for i in range(4)
        ]
        splits = assign_grouped_splits(recs, group_key="speaker_id", ratios=(0.75, 0.125, 0.125))
        rep = verify_zero_group_leakage(splits, ["speaker_id", "book_id", "id"])
        self.assertTrue(rep["ok"])

        # Deliberate leak MUST raise ValueError
        bad_splits = {
            "train": [{"speaker_id": "s1", "id": "a"}],
            "test": [{"speaker_id": "s1", "id": "b"}],
        }
        with self.assertRaises(ValueError):
            verify_zero_group_leakage(bad_splits, ["speaker_id"])

        safe, excl = filter_musan_librivox_speech(
            [
                "/data/musan/noise/free-sound/n1.wav",
                "/data/musan/music/fma/m1.wav",
                "/data/musan/speech/librivox/speech-librivox-0001.wav",
            ]
        )
        self.assertEqual(len(safe), 2)
        self.assertEqual(len(excl), 1)

    def test_shortcut_audit_catches_biased_dataset_and_passes_balanced(self):
        rng = np.random.default_rng(42)
        n = 120
        y = np.array([0] * 60 + [1] * 60, dtype=np.int32)

        # Biased shortcut: clean=24kHz (1.0), defective=16kHz (0.66)
        X_biased = np.stack([np.where(y == 0, 1.0, 0.66) + rng.normal(0, 0.02, n), rng.normal(0, 1, n)], axis=1)
        res_bad = run_metadata_shortcut_audit(X_biased, {"noise": y}, max_allowed_auc=0.65)
        self.assertFalse(res_bad.passed)
        self.assertGreater(res_bad.worst_auc, 0.90)

        # Decorrelated nuisance features: should pass
        X_clean = rng.normal(0, 1, size=(n, 3))
        res_ok = run_metadata_shortcut_audit(X_clean, {"noise": y}, max_allowed_auc=0.65)
        self.assertTrue(res_ok.passed)

    def test_corruptions_severity_and_ctc_viterbi_fusion(self):
        clean = _synth_clean_vocal(24000, 1.6)
        silver = generate_clean_acoustic_activity(clean, 24000)
        self.assertEqual(len(silver.y_vocal), canonical_num_frames(len(clean), 24000))
        self.assertGreater(float(np.mean(silver.y_vocal)), 0.70)

        # Test CTC Viterbi forced aligner on toy log-probs
        T_toy = 20
        lp = np.full((T_toy, 5), -5.0, dtype=np.float64)
        lp[:, 0] = -0.1  # blank default
        lp[4:7, 1] = -0.05
        lp[10:14, 2] = -0.05
        mask = viterbi_ctc_forced_align(lp, [1, 2], blank_id=0)
        self.assertTrue(np.any(mask[4:7]))
        self.assertTrue(np.any(mask[10:14]))
        self.assertFalse(np.any(mask[:3]))

        # Test corruption synthesis produces finite tensors, valid masks, and exact shapes
        rng = np.random.default_rng(123)
        sample = synthesize_training_example(clean, 24000, rng=rng, recipe_split="test_unseen")
        T = canonical_num_frames(len(sample.stereo), sample.sr)
        self.assertEqual(sample.targets.shape, (T, len(TARGET_NAMES)))
        self.assertEqual(sample.validity_mask.shape, (T, len(TARGET_NAMES)))
        self.assertTrue(np.all(np.isfinite(sample.stereo)))
        self.assertLessEqual(float(np.max(np.abs(sample.stereo))), 1.0001)

        # v1.1 DSP 50 Hz predictor must match exact canonical T
        dsp_pred = predict_v1_1_dsp_50hz(sample.stereo, sample.sr)
        self.assertEqual(dsp_pred.shape, (T, len(TARGET_NAMES)))


class TestMetricsAndRepoHygiene(unittest.TestCase):
    def test_metrics_cluster_bootstrap_and_go_nogo_gate(self):
        yt = np.zeros((100, 5), dtype=np.float32)
        yp = np.full((100, 5), 0.1, dtype=np.float32)
        ym = np.ones((100, 5), dtype=np.float32)
        yt[20:80, 0] = 1.0
        yp[20:80, 0] = 0.9
        yt[30:50, 1] = 1.0
        yp[30:50, 1] = 0.85
        m = evaluate_multitask_frames(yt, yp, ym)
        self.assertEqual(m["vocal_activity_f1"], 1.0)
        self.assertEqual(m["defect_macro_f1"], 1.0)

        bnd = evaluate_boundary_preservation([yp[:, 0]], [(0.40, 1.60)], [2.0], trim_pad_sec=0.06)
        self.assertEqual(bnd["raw_pre_collar"]["head_loss_mean_ms"], 0.0)
        self.assertEqual(bnd["padded_post_collar"]["vocal_loss_rate"], 0.0)

        boot = paired_cluster_bootstrap_diff([0.60, 0.62, 0.58, 0.61], [0.70, 0.72, 0.69, 0.71], ["s1", "s2", "s3", "s4"])
        self.assertGreater(boot["ci95_lo"], 0.05)

        gate_go = evaluate_pilot_go_nogo(0.70, 0.76, 0.01, 0.008, 0.06, 0.82, 0.80)
        self.assertEqual(gate_go["verdict"], "GO_SCALE_STEP4")
        gate_hold = evaluate_pilot_go_nogo(0.70, 0.71, 0.01, 0.008, 0.06, 0.82, 0.80)
        self.assertEqual(gate_hold["verdict"], "HOLD_INVESTIGATE")

    def test_training_scripts_syntax_and_colab_notebook_valid(self):
        root = Path(__file__).resolve().parents[1]
        for py in sorted((root / "training" / "frameguard").glob("*.py")):
            ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

        nb_path = root / "training" / "frameguard" / "PrismClean_FrameGuard_Pilot_Colab.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        # P0-1 regression: official Zenodo 1193957 filename is VocalSet.zip, never VocalSet11.zip
        self.assertIn("VocalSet.zip", nb_text)
        self.assertNotIn("VocalSet11.zip", nb_text)

        nb = json.loads(nb_text)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx + 1}")


class TestCodexRound2Regressions(unittest.TestCase):
    def test_p0_6_calibration_and_eval_agree_on_missed_vocal_counterexample(self):
        """Codex P0-6 exact counterexample: 50 zero predictions over [0.1, 0.9] -> 100% vocal loss & infeasible."""
        zeros = np.zeros(50, dtype=np.float32)
        cal = calibrate_risk_controlled_thresholds(
            [zeros], [(0.1, 0.9)], [1.0], max_vocal_loss_rate=0.01, trim_pad_sec=0.06
        )
        ev = evaluate_boundary_preservation(
            [zeros], [(0.1, 0.9)], [1.0], enter_thresh=cal.enter_thresh, exit_thresh=cal.exit_thresh, trim_pad_sec=0.06
        )
        self.assertFalse(cal.feasible)
        self.assertAlmostEqual(cal.achieved_vocal_loss_rate, 1.0, places=5)
        self.assertAlmostEqual(ev["padded_post_collar"]["vocal_loss_rate"], 1.0, places=5)

    def test_p0_5_go_nogo_gate_fails_closed_on_incomplete_or_infeasible(self):
        """Missing E2/E3, infeasible risk calibration, low E3 positives, or NaN MUST return HOLD_INCOMPLETE."""
        g1 = evaluate_pilot_go_nogo(0.70, 0.78, 0.01, 0.008, None, 0.82, 0.80, e2_complete=False)
        self.assertEqual(g1["verdict"], "HOLD_INCOMPLETE")
        g2 = evaluate_pilot_go_nogo(None, None, 0.01, 0.008, 0.05, 0.82, 0.80, e3_complete=False)
        self.assertEqual(g2["verdict"], "HOLD_INCOMPLETE")
        g3 = evaluate_pilot_go_nogo(0.70, 0.78, 0.01, 0.008, 0.05, 0.82, 0.80, val_calibration_feasible=False)
        self.assertEqual(g3["verdict"], "HOLD_INCOMPLETE")
        g4 = evaluate_pilot_go_nogo(0.70, 0.78, 0.01, 0.008, 0.05, 0.82, 0.80, e3_positive_frames=10)
        self.assertEqual(g4["verdict"], "HOLD_INCOMPLETE")

    def test_p1_average_precision_tie_invariance(self):
        """Codex P1 exact counterexample: tied [0, 0] MUST give AP=0.5 regardless of label ordering."""
        self.assertAlmostEqual(compute_average_precision([1, 0], [0.0, 0.0]), 0.5, places=6)
        self.assertAlmostEqual(compute_average_precision([0, 1], [0.0, 0.0]), 0.5, places=6)

    def test_p1_ctc_feasibility_and_word_delimiter_exclusion(self):
        """Infeasible CTC transcripts return None; word delimiter token is excluded from vocal mask."""
        lp_short = np.zeros((3, 5), dtype=np.float64)
        # Repeated tokens [1, 1, 1] require 3 + 2 = 5 frames > 3 -> infeasible -> None
        self.assertIsNone(viterbi_ctc_forced_align(lp_short, [1, 1, 1], blank_id=0))

        lp = np.full((12, 5), -6.0, dtype=np.float64)
        lp[:, 0] = -0.1
        lp[2:4, 1] = -0.05
        lp[5:7, 4] = -0.05  # token 4 = word delimiter '|'
        lp[8:10, 2] = -0.05
        mask = viterbi_ctc_forced_align(lp, [1, 4, 2], blank_id=0, non_speech_ids=[4])
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertTrue(np.any(mask[2:4]))
        self.assertFalse(np.any(mask[5:7]))  # delimiter pause must NOT be marked vocal
        self.assertTrue(np.any(mask[8:10]))

    def test_p1_resumable_batch_sampler_stratified_cap_counterfactual_and_odd_lag(self):
        # ResumableBatchSampler exact mid-epoch cursor continuation
        s_full = list(ResumableBatchSampler(37, 8, seed=99, epoch=2, shuffle=True, start_batch=0))
        s_res = list(ResumableBatchSampler(37, 8, seed=99, epoch=2, shuffle=True, start_batch=2))
        self.assertEqual(s_res, s_full[2:])

        # Stratified round-robin spreads across all speakers
        recs = [{"id": f"s{s}_{i}", "speaker_id": f"spk{s}", "duration_sec": 2.0} for s in range(5) for i in range(10)]
        capped = stratified_round_robin_cap(recs, group_key="speaker_id", max_items=10, seed=42)
        self.assertEqual(len({r["speaker_id"] for r in capped}), 5)

        # Paired bandwidth counterfactual preserves targets and cuts >8 kHz
        clean = _synth_clean_vocal(24000, 1.5)
        rng = np.random.default_rng(11)
        s_full_ex = synthesize_training_example(clean, 24000, rng=rng, recipe_split="test_unseen")
        s_cf = apply_post_bandwidth_counterfactual(s_full_ex, cutoff_hz=7600.0)
        np.testing.assert_array_equal(s_full_ex.targets, s_cf.targets)
        feats_cf = extract_physics_features(s_cf.stereo, s_cf.sr)
        self.assertLess(float(np.median(feats_cf[:, 14])), 0.02)

        # Odd-sample lag recovery in E3 FFT aligner (+7 and -13 samples!)
        ref = _synth_clean_vocal(24000, 1.0)
        for true_lag in (7, -13):
            shifted = np.zeros_like(ref)
            if true_lag >= 0:
                shifted[true_lag:] = ref[:-true_lag] * 0.6
            else:
                shifted[:true_lag] = ref[-true_lag:] * 0.6
            _, est_lag, _ = _align_separated_to_reference(shifted, ref, 24000)
            self.assertEqual(est_lag, true_lag)

        # Shortcut audit fails loudly on insufficient support (all-zero target)
        X = np.random.default_rng(1).normal(size=(40, 2))
        res_insuff = run_metadata_shortcut_audit(X, {"empty_cls": np.zeros(40, dtype=np.int32)})
        self.assertFalse(res_insuff.passed)
        self.assertIn("empty_cls", res_insuff.insufficient_support_targets)

        # Pooled-frame cluster bootstrap exactness
        yt_l = [np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=np.float32) for _ in range(4)]
        pa_l = [np.array([[0, 0.2, 0, 0, 0], [0, 0, 0.2, 0, 0]], dtype=np.float32) for _ in range(4)]
        pb_l = [np.array([[0, 0.9, 0, 0, 0], [0, 0, 0.9, 0, 0]], dtype=np.float32) for _ in range(4)]
        vm_l = [np.ones((2, 5), dtype=np.float32) for _ in range(4)]
        boot = paired_cluster_bootstrap_pooled_defect_f1_diff(yt_l, pa_l, pb_l, vm_l, ["g1", "g2", "g3", "g4"])
        self.assertAlmostEqual(boot["point_diff"], 1.0, places=5)
        self.assertAlmostEqual(boot["ci95_lo"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
