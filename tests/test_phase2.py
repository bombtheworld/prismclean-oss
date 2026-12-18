"""
Comprehensive Phase 2 unit & adversarial tests for PrismClean OSS:
- Section A (A01-A12): Optional pluggable speaker-consistency outlier filter
- Section B (B01-B13): Verified exporters (seed-vc, rvc, f5-tts) + review overrides
- Section C (C01-C12): Slim zero-dependency PrismClean Studio Web Audit UI
"""

from __future__ import annotations

from contextlib import redirect_stderr
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import wave
import numpy as np

from prismclean.adapters.audio import (
    AudioVocalAdapter,
    _decode_to_stereo_float,
    _read_wav_pcm_stereo,
)
from prismclean.cli import main as cli_main
from prismclean.core.model import PrismCleanNet
from prismclean.core.pipeline import PrismCleanPipeline
from prismclean.core.review import (
    ManifestError,
    ReviewConflictError,
    ReviewOverrideError,
    ReviewOverrideStore,
    compute_file_sha256,
    load_and_validate_manifest,
    resolve_record_artifact_path,
)
from prismclean.core.speaker import (
    CallableSpeakerEmbedder,
    EmbeddingResult,
    MfccTimbreEmbedder,
    ResemblyzerEmbedder,
    SpeakerBackendUnavailableError,
    SpeechBrainEmbedder,
    score_speaker_consistency,
)
from prismclean.exporters import (
    AudioConversionError,
    AudioValidationError,
    ExportEmptyError,
    ExportError,
    F5_TEMPLATE_FILENAME,
    F5TTSExporter,
    RVCExporter,
    SeedVCExporter,
    TranscriptValidationError,
    load_transcript_mapping,
    parse_f5_metadata_csv,
    regenerate_f5_metadata,
)
from prismclean.report import write_html_report
from prismclean.studio import create_studio_server, parse_byte_range


def _write_wav(path: str, samples: np.ndarray, sr: int = 44100) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    nch = 1 if samples.ndim == 1 else samples.shape[1]
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _synth_formant_voice(
    dur: float,
    sr: int,
    *,
    f0: float = 220.0,
    formants: tuple[tuple[float, float], ...] = ((650.0, 1.0), (1400.0, 0.7), (2600.0, 0.35)),
    amp: float = 0.22,
    phase_seed: int = 0,
) -> np.ndarray:
    """Synthesize a deterministic harmonic signal shaped by Gaussian spectral formants."""
    rng = np.random.default_rng(phase_seed)
    n = int(round(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False)
    sig = np.zeros(n, dtype=np.float64)
    nyq = 0.48 * sr
    h = 1
    while h * f0 < nyq and h <= 24:
        freq = h * f0
        gain = 0.0
        for fc, fw in formants:
            gain += fw * np.exp(-0.5 * ((freq - fc) / (0.22 * fc)) ** 2)
        if gain > 0.02:
            ph = float(rng.uniform(0, 2 * np.pi))
            sig += gain * np.sin(2.0 * np.pi * freq * t + ph)
        h += 1
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-9
    return (sig / rms * amp).astype(np.float32)


def _create_sample_run(
    td: str,
    *,
    sr: int = 44100,
    include_antiphase: bool = True,
    trim_edges: bool = True,
    n_clean: int = 5,
    extra_kwargs: dict | None = None,
) -> tuple[str, str, str]:
    """Create a realistic synthetic run with clean slices and optional anti-phase quarantine."""
    raw_dir = os.path.join(td, "raw")
    out_dir = os.path.join(td, "run")
    os.makedirs(raw_dir, exist_ok=True)
    for i in range(n_clean):
        sig = _synth_formant_voice(
            3.0, sr, f0=210.0 + i * 12.0, amp=0.22, phase_seed=10 + i
        )
        _write_wav(os.path.join(raw_dir, f"clean_{i}.wav"), sig, sr)

    if include_antiphase:
        t = np.linspace(0.0, 3.0, int(sr * 3.0), endpoint=False)
        tone = (0.24 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        anti = np.stack([tone, -tone], axis=1)
        _write_wav(os.path.join(raw_dir, "bad_antiphase.wav"), anti, sr)

    kw = dict(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0, trim_subslice_edges=trim_edges)
    if extra_kwargs:
        kw.update(extra_kwargs)
    adapter = AudioVocalAdapter(**kw)
    pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=60, seed=42))
    pipeline.run(raw_dir, out_dir)
    return raw_dir, out_dir, os.path.join(out_dir, "manifest.json")


class TestSectionASpeakerFilter(unittest.TestCase):
    """Adversarial suite A01-A12 for optional pluggable speaker-consistency filter."""

    def test_a01_filter_disabled_preserves_phase1_outputs(self):
        sr = 44100
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out1 = os.path.join(td, "out1")
            out2 = os.path.join(td, "out2")
            os.makedirs(raw_dir)
            for i in range(5):
                sig = _synth_formant_voice(2.8, sr, f0=220.0 + i * 10.0, phase_seed=i)
                _write_wav(os.path.join(raw_dir, f"v_{i}.wav"), sig, sr)

            a1 = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            a2 = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0, speaker_backend="none")
            s1 = PrismCleanPipeline(a1, PrismCleanNet(epochs=60, seed=42)).run(raw_dir, out1)
            s2 = PrismCleanPipeline(a2, PrismCleanNet(epochs=60, seed=42)).run(raw_dir, out2)

            self.assertEqual([d.status for d in s1.decisions], [d.status for d in s2.decisions])
            for d1, d2 in zip(s1.decisions, s2.decisions):
                self.assertAlmostEqual(d1.quality_score, d2.quality_score, places=8)
                self.assertEqual(compute_file_sha256(d1.output_path), compute_file_sha256(d2.output_path))

    def test_a02_missing_neural_deps_and_contradictory_flags_fail_before_output(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "should_not_exist")
            os.makedirs(raw_dir)
            _write_wav(os.path.join(raw_dir, "a.wav"), _synth_formant_voice(2.5, 44100), 44100)

            # Simulate missing optional neural packages deterministically regardless of host env
            missing_mods = {
                "resemblyzer": None,
                "speechbrain": None,
                "speechbrain.inference": None,
                "speechbrain.inference.speaker": None,
            }
            with mock.patch.dict(sys.modules, missing_mods):
                for backend_name in ("resemblyzer", "speechbrain"):
                    adapter = AudioVocalAdapter(speaker_backend=backend_name)
                    pipeline = PrismCleanPipeline(adapter, PrismCleanNet(epochs=20, seed=42))
                    with self.assertRaises(SpeakerBackendUnavailableError):
                        pipeline.run(raw_dir, out_dir)
                    self.assertFalse(os.path.exists(out_dir), f"Output dir created despite missing {backend_name}")

        # Contradictory API & CLI checks
        with self.assertRaises(ValueError):
            AudioVocalAdapter(speaker_backend="none", speaker_min_sim=0.7)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(speaker_backend="mfcc", speaker_min_sim=float("nan"))
        with self.assertRaises(ValueError):
            AudioVocalAdapter(speaker_backend="mfcc", speaker_min_sim=1.5)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(speaker_backend="mfcc", speaker_min_sim=-1.2)

        for bad_argv in (
            ["clean", "in_dir", "--out", "out_dir", "--speaker-filter", "--speaker-backend", "none"],
            ["clean", "in_dir", "--out", "out_dir", "--speaker-min-sim", "0.7"],
            ["clean", "in_dir", "--out", "out_dir", "--speaker-filter", "--speaker-min-sim", "nan"],
            ["clean", "in_dir", "--out", "out_dir", "--speaker-filter", "--speaker-min-sim", "1.5"],
        ):
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_a03_silence_dc_near_zero_short_and_nan_never_fabricate_similarity(self):
        emb = MfccTimbreEmbedder()
        sr = 44100
        cases = [
            np.zeros(sr * 2, dtype=np.float32),
            np.full(sr * 2, 0.25, dtype=np.float32),  # Pure DC
            np.full(sr * 2, 1e-7, dtype=np.float32),  # Near-zero
            np.ones(100, dtype=np.float32) * 0.2,     # Too short (< window)
            np.array([0.1, float("nan"), 0.2] * 1000, dtype=np.float32),
        ]
        results = [emb.embed(sig, sr) for sig in cases]
        for r in results:
            self.assertFalse(r.valid)
            self.assertIsNone(r.vector)
            self.assertIsNotNone(r.reason)

        # Mix invalid embeddings with valid ones -> invalid stays similarity=None, never 0.0 or 1.0
        v_good = np.array([1.0, 0.0, 0.0, 0.0])
        embs = [EmbeddingResult(v_good, True)] * 4 + [results[0], results[1]]
        scored = score_speaker_consistency(
            embs, [True] * 6, backend_name="mfcc", is_neural_verification=False, min_sim=0.75
        )
        self.assertEqual(scored.status, "applied")
        self.assertIsNone(scored.items[4].similarity)
        self.assertIsNone(scored.items[5].similarity)
        self.assertFalse(scored.items[4].is_outlier)
        self.assertFalse(scored.items[4].embed_valid)

    def test_a04_a05_all_flagged_and_small_populations_abstain(self):
        v = np.array([1.0, 0.0, 0.0])
        # A04: All candidates hard-flagged -> eligible_mask all False
        r_all_flagged = score_speaker_consistency(
            [EmbeddingResult(v, True)] * 5,
            [False] * 5,
            backend_name="mfcc",
            is_neural_verification=False,
            min_sim=0.75,
        )
        self.assertEqual(r_all_flagged.status, "abstained")
        self.assertIsNone(r_all_flagged.centroid)
        self.assertEqual(r_all_flagged.outlier_count, 0)

        # A05: Singleton & 2-item populations abstain deterministically (min_ref_slices=3)
        for count in (1, 2):
            r_small = score_speaker_consistency(
                [EmbeddingResult(v, True)] * count,
                [True] * count,
                backend_name="mfcc",
                is_neural_verification=False,
                min_sim=0.75,
                min_ref_slices=3,
            )
            self.assertEqual(r_small.status, "abstained")
            self.assertIn("insufficient_eligible_slices", r_small.abstain_reason or "")
            self.assertTrue(all(item.similarity is None for item in r_small.items))

    def test_a06_identical_embeddings_zero_dispersion_irls_finite(self):
        v = np.array([0.6, 0.8, 0.0, 0.0])
        res = score_speaker_consistency(
            [EmbeddingResult(v.copy(), True)] * 8,
            [True] * 8,
            backend_name="custom",
            is_neural_verification=False,
            min_sim=0.8,
        )
        self.assertEqual(res.status, "applied")
        self.assertEqual(res.outlier_count, 0)
        self.assertTrue(np.all(np.isfinite(res.centroid)))
        for item in res.items:
            self.assertAlmostEqual(item.similarity, 1.0, places=6)

    def test_a07_a08_a09_mixtures_explicit_ref_and_threshold_boundary(self):
        v_target = np.array([1.0, 0.0, 0.0, 0.0])
        v_impostor = np.array([0.0, 1.0, 0.0, 0.0])

        # A07: 80/20 -> target wins, impostors flagged
        embs_80_20 = [EmbeddingResult(v_target, True)] * 8 + [EmbeddingResult(v_impostor, True)] * 2
        res_80 = score_speaker_consistency(
            embs_80_20, [True] * 10, backend_name="custom", is_neural_verification=True, min_sim=0.7
        )
        self.assertEqual([it.is_outlier for it in res_80.items], [False] * 8 + [True] * 2)

        # A07: 40/60 -> majority impostor dominates dataset centroid (documents majority assumption)
        embs_40_60 = [EmbeddingResult(v_target, True)] * 4 + [EmbeddingResult(v_impostor, True)] * 6
        res_40 = score_speaker_consistency(
            embs_40_60, [True] * 10, backend_name="custom", is_neural_verification=True, min_sim=0.7
        )
        self.assertEqual([it.is_outlier for it in res_40.items], [True] * 4 + [False] * 6)

        # A07: 50/50 deterministic tie-handling (finite, no crash, permutation-stable)
        embs_50_50 = [EmbeddingResult(v_target, True)] * 5 + [EmbeddingResult(v_impostor, True)] * 5
        res_50_a = score_speaker_consistency(
            embs_50_50, [True] * 10, backend_name="custom", is_neural_verification=True, min_sim=0.7
        )
        res_50_b = score_speaker_consistency(
            list(reversed(embs_50_50)), [True] * 10, backend_name="custom", is_neural_verification=True, min_sim=0.7
        )
        self.assertEqual(res_50_a.status, "applied")
        self.assertEqual(res_50_a.outlier_count, res_50_b.outlier_count)
        self.assertTrue(all(it.similarity is not None and np.isfinite(it.similarity) for it in res_50_a.items))

        # A08: Explicit reference contradicts 60% majority -> reference takes precedence!
        res_ref = score_speaker_consistency(
            embs_40_60,
            [True] * 10,
            backend_name="custom",
            is_neural_verification=True,
            min_sim=0.7,
            reference_embedding=EmbeddingResult(v_target, True),
        )
        self.assertEqual(res_ref.centroid_source, "reference_file")
        self.assertEqual([it.is_outlier for it in res_ref.items], [False] * 4 + [True] * 6)

        # A09: Exact threshold equality vs ±epsilon (< min_sim strict inequality)
        min_sim = 0.8
        eps = 1e-6
        vec_eq = np.array([min_sim, np.sqrt(1.0 - min_sim ** 2), 0.0, 0.0])
        vec_lo = np.array([min_sim - eps, np.sqrt(1.0 - (min_sim - eps) ** 2), 0.0, 0.0])
        vec_hi = np.array([min_sim + eps, np.sqrt(1.0 - (min_sim + eps) ** 2), 0.0, 0.0])
        res_eps = score_speaker_consistency(
            [EmbeddingResult(vec_eq, True), EmbeddingResult(vec_lo, True), EmbeddingResult(vec_hi, True)],
            [True, True, True],
            backend_name="custom",
            is_neural_verification=True,
            min_sim=min_sim,
            reference_embedding=EmbeddingResult(v_target, True),
        )
        self.assertFalse(res_eps.items[0].is_outlier, "similarity == min_sim must NOT be flagged")
        self.assertTrue(res_eps.items[1].is_outlier, "similarity == min_sim - eps MUST be flagged")
        self.assertFalse(res_eps.items[2].is_outlier, "similarity == min_sim + eps must NOT be flagged")

    def test_a10_mfcc_gain_invariance_and_timbre_separation(self):
        sr = 44100
        emb = MfccTimbreEmbedder()
        # Same formant envelope at 2 different gains (-24 dB vs -6 dB) -> very high similarity
        v_quiet = _synth_formant_voice(2.5, sr, f0=220.0, amp=0.05, phase_seed=1)
        v_loud = _synth_formant_voice(2.5, sr, f0=220.0, amp=0.40, phase_seed=1)
        e_quiet = emb.embed(v_quiet, sr)
        e_loud = emb.embed(v_loud, sr)
        self.assertTrue(e_quiet.valid and e_loud.valid)
        gain_sim = float(np.dot(e_quiet.vector, e_loud.vector))
        self.assertGreater(gain_sim, 0.99, f"Expected near-exact gain invariance, got {gain_sim}")

        # Strongly shifted formant envelope (simulated distinct voice/channel) -> clearly lower similarity
        v_other = _synth_formant_voice(
            2.5,
            sr,
            f0=130.0,
            formants=((320.0, 1.0), (900.0, 0.5), (3800.0, 0.8)),
            amp=0.22,
            phase_seed=99,
        )
        e_other = emb.embed(v_other, sr)
        self.assertTrue(e_other.valid)
        cross_sim = float(np.dot(e_loud.vector, e_other.vector))
        self.assertLess(cross_sim, gain_sim - 0.15)

    def test_a11_a12_permutation_invariance_and_large_population_bounded_memory(self):
        rng = np.random.default_rng(1234)
        base_target = np.zeros(38, dtype=np.float64)
        base_target[0] = 1.0
        base_out = np.zeros(38, dtype=np.float64)
        base_out[1] = 1.0

        # A11: Permuted input order yields reproducible decisions
        vecs = []
        for _ in range(18):
            v = base_target + rng.normal(0.0, 0.08, size=38)
            vecs.append(v / np.linalg.norm(v))
        for _ in range(3):
            v = base_out + rng.normal(0.0, 0.08, size=38)
            vecs.append(v / np.linalg.norm(v))

        embs_orig = [EmbeddingResult(v, True) for v in vecs]
        perm = rng.permutation(len(vecs))
        embs_perm = [embs_orig[i] for i in perm]

        r1 = score_speaker_consistency(embs_orig, [True] * len(vecs), backend_name="mfcc", is_neural_verification=False, min_sim=0.75)
        r2 = score_speaker_consistency(embs_perm, [True] * len(vecs), backend_name="mfcc", is_neural_verification=False, min_sim=0.75)
        for new_pos, old_pos in enumerate(perm):
            self.assertEqual(r1.items[old_pos].is_outlier, r2.items[new_pos].is_outlier)
            self.assertAlmostEqual(r1.items[old_pos].similarity, r2.items[new_pos].similarity, places=6)

        # A12: Large synthetic population (N=4000, D=38) runs quickly with bounded memory
        n_large = 4000
        V = np.repeat(base_target[None, :], n_large, axis=0) + rng.normal(0.0, 0.06, size=(n_large, 38))
        V[-100:] = base_out[None, :] + rng.normal(0.0, 0.06, size=(100, 38))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        embs_large = [EmbeddingResult(V[i], True) for i in range(n_large)]
        r_large = score_speaker_consistency(
            embs_large, [True] * n_large, backend_name="mfcc", is_neural_verification=False, min_sim=0.75
        )
        self.assertEqual(r_large.status, "applied")
        self.assertEqual(r_large.outlier_count, 100)

    def test_a13_pipeline_e2e_preserves_acoustic_hard_flags_and_serializes_config(self):
        """Speaker filter must never rescue acoustically flagged clips and must persist full DSP metadata."""
        sr = 44100
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)
            for i in range(5):
                sig = _synth_formant_voice(2.8, sr, f0=220.0 + i * 8.0, phase_seed=i)
                _write_wav(os.path.join(raw_dir, f"target_{i}.wav"), sig, sr)
            # Same-timbre target voice, but hard-clipped -> MUST remain quarantined!
            clipped = np.clip(4.0 * _synth_formant_voice(2.8, sr, f0=225.0, phase_seed=9), -1.0, 1.0)
            _write_wav(os.path.join(raw_dir, "target_clipped.wav"), clipped, sr)
            # Distinct formant envelope (timbre outlier)
            intruder = _synth_formant_voice(
                2.8, sr, f0=120.0, formants=((300.0, 1.0), (850.0, 0.5), (4200.0, 0.9)), phase_seed=50
            )
            _write_wav(os.path.join(raw_dir, "intruder.wav"), intruder, sr)

            rc = cli_main(
                [
                    "clean",
                    raw_dir,
                    "--out",
                    out_dir,
                    "--min-slice",
                    "2.0",
                    "--max-slice",
                    "6.0",
                    "--epochs",
                    "50",
                    "--speaker-filter",
                    "--speaker-min-sim",
                    "0.82",
                ]
            )
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                m = json.load(f)
            spk_cfg = m["adapter_config"]["speaker_filter"]
            self.assertTrue(spk_cfg["enabled"])
            self.assertEqual(spk_cfg["embedder"]["backend"], "mfcc")
            self.assertIn("dsp_params", spk_cfg["embedder"])
            self.assertIn("limitations", spk_cfg["embedder"])

            by_src = {r["source"]: r for r in m["records"]}
            self.assertEqual(by_src["target_clipped.wav"]["status"], "quarantine")
            self.assertEqual(by_src["intruder.wav"]["status"], "quarantine")
            self.assertTrue(by_src["intruder.wav"]["metadata"]["speaker_outlier"])


class TestSectionBExporters(unittest.TestCase):
    """Adversarial suite B01-B13 for Seed-VC, RVC, and F5-TTS exporters."""

    def _build_synthetic_manifest(self, run_dir: str, wav_specs: list[tuple[str, int, int, str, int]]) -> str:
        """
        Helper creating a minimal valid manifest.json with custom exact-frame WAV artifacts.
        wav_specs: [(record_id, nframes, sr, status, nch), ...]
        """
        cleaned_dir = os.path.join(run_dir, "cleaned")
        quar_dir = os.path.join(run_dir, "quarantine")
        os.makedirs(cleaned_dir, exist_ok=True)
        os.makedirs(quar_dir, exist_ok=True)

        records = []
        for idx, (rec_id, nframes, sr, status, nch) in enumerate(wav_specs):
            t = np.arange(nframes, dtype=np.float64) / sr
            sig = (0.22 * np.sin(2.0 * np.pi * (330.0 + idx * 20.0) * t)).astype(np.float32)
            arr = sig if nch == 1 else np.stack([sig, -sig], axis=1)
            subdir = quar_dir if status == "quarantine" else cleaned_dir
            out_path = os.path.join(subdir, f"{rec_id}.wav")
            _write_wav(out_path, arr, sr)
            records.append(
                {
                    "id": rec_id,
                    "source": f"src_{idx}.wav",
                    "status": status,
                    "quality_score": 88.0 if status != "quarantine" else 20.0,
                    "anomaly_score": 0.1,
                    "reasons": [] if status != "quarantine" else ["反相测试"],
                    "repair_notes": [],
                    "output_path": out_path,
                    "metadata": {
                        "source_path": os.path.join(run_dir, "fake_src", f"src_{idx}.wav"),
                        "sample_rate": sr,
                        "raw_start_samp": 0,
                        "raw_end_samp": nframes,
                        "trimmed_start_samp": 0,
                        "trimmed_end_samp": nframes,
                        "duration_sec": round(nframes / sr, 6),
                    },
                    "features": {},
                }
            )
        manifest_path = os.path.join(run_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"domain": "audio_vocal", "records": records}, f, indent=2)
        return manifest_path

    def test_b01_seed_vc_exact_inclusive_frame_boundaries(self):
        sr = 22050
        with tempfile.TemporaryDirectory() as td:
            run_dir = os.path.join(td, "run")
            manifest_path = self._build_synthetic_manifest(
                run_dir,
                [
                    ("too_short", sr - 1, sr, "repaired", 1),
                    ("exact_min", sr, sr, "repaired", 1),
                    ("exact_max", 30 * sr, sr, "repaired", 1),
                    ("too_long", 30 * sr + 1, sr, "repaired", 1),
                ],
            )
            out_dir = os.path.join(td, "seedvc_out")
            receipt = SeedVCExporter(target_sr=sr).export(manifest_path, out_dir)
            exported_ids = [it["id"] for it in receipt["exported"]]
            skipped_ids = [it["id"] for it in receipt["skipped_duration"]]
            self.assertEqual(exported_ids, ["exact_min", "exact_max"])
            self.assertEqual(skipped_ids, ["too_short", "too_long"])
            self.assertEqual(
                set(os.listdir(os.path.join(out_dir, "dataset"))),
                {"exact_min.wav", "exact_max.wav"},
            )

    def test_b02_f5_duration_boundaries_after_resampling(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = os.path.join(td, "run")
            # 0.35s @ 44100 Hz (< 0.4s after resampling to 24kHz) vs 0.45s @ 44100 Hz (>= 0.4s)
            manifest_path = self._build_synthetic_manifest(
                run_dir,
                [
                    ("short_clip", int(0.35 * 44100), 44100, "repaired", 1),
                    ("valid_clip", int(0.50 * 44100), 44100, "repaired", 1),
                ],
            )
            tx_path = os.path.join(td, "tx.json")
            with open(tx_path, "w", encoding="utf-8") as f:
                json.dump({"short_clip": "Too short clip.", "valid_clip": "Valid twenty-four kilohertz clip."}, f)

            out_dir = os.path.join(td, "f5_out")
            receipt = F5TTSExporter(target_sr=24000, transcripts_path=tx_path).export(manifest_path, out_dir)
            self.assertEqual([it["id"] for it in receipt["exported"]], ["valid_clip"])
            self.assertEqual([it["id"] for it in receipt["skipped_duration"]], ["short_clip"])
            # Independently verify resampled WAV is exact 24000 Hz mono PCM16
            wav_p = receipt["exported"][0]["audio_file"]
            with wave.open(wav_p, "rb") as w:
                self.assertEqual(w.getframerate(), 24000)
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertGreaterEqual(w.getnframes(), int(0.4 * 24000))

    def test_b03_b04_rvc_flat_clean_dir_and_all_supported_sample_rates(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)

            # B03: Pre-populated trainset with hidden .DS_Store, subdir, and stale file must refuse by default
            rvc_dirty = os.path.join(td, "rvc_dirty")
            os.makedirs(os.path.join(rvc_dirty, "trainset", "nested_subdir"))
            with open(os.path.join(rvc_dirty, "trainset", ".DS_Store"), "wb") as f:
                f.write(b"junk")
            with open(os.path.join(rvc_dirty, "trainset", "stale.txt"), "w") as f:
                f.write("stale")

            with self.assertRaises(ExportError):
                RVCExporter(target_sr=40000, clean_target=False).export(manifest_path, rvc_dirty)

            # With clean_target=True -> clean flat WAV-only trainset
            rcpt = RVCExporter(target_sr=40000, clean_target=True).export(manifest_path, rvc_dirty)
            entries = os.listdir(os.path.join(rvc_dirty, "trainset"))
            self.assertEqual(len(entries), rcpt["counts"]["exported"])
            for entry in entries:
                self.assertFalse(entry.startswith("."))
                self.assertTrue(entry.endswith(".wav"))
                self.assertTrue(os.path.isfile(os.path.join(rvc_dirty, "trainset", entry)))
            # Receipt sits OUTSIDE trainset/
            self.assertTrue(os.path.isfile(os.path.join(rvc_dirty, "export_receipt.json")))

            # B04: Verify all supported sample rates independently
            for rvc_sr in (32000, 40000, 48000):
                out_sr = os.path.join(td, f"rvc_{rvc_sr}")
                r = RVCExporter(target_sr=rvc_sr).export(manifest_path, out_sr)
                for item in r["exported"]:
                    with wave.open(item["path"], "rb") as w:
                        self.assertEqual(w.getframerate(), rvc_sr)
                        self.assertEqual(w.getnchannels(), 1)
                        self.assertEqual(w.getsampwidth(), 2)

            for svc_sr in (22050, 44100):
                out_svc = os.path.join(td, f"svc_{svc_sr}")
                r = SeedVCExporter(target_sr=svc_sr).export(manifest_path, out_svc)
                for item in r["exported"]:
                    with wave.open(item["path"], "rb") as w:
                        self.assertEqual(w.getframerate(), svc_sr)
                        self.assertEqual(w.getnchannels(), 1)
                        self.assertEqual(w.getsampwidth(), 2)

    def test_b05_missing_or_failed_converter_leaves_no_partial_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            out_missing = os.path.join(td, "out_missing_tool")
            with mock.patch("prismclean.exporters.base.shutil.which", return_value=None):
                with self.assertRaises(AudioConversionError):
                    RVCExporter(target_sr=40000).export(manifest_path, out_missing)
            self.assertFalse(os.path.exists(os.path.join(out_missing, "export_receipt.json")))
            self.assertFalse(os.path.exists(os.path.join(out_missing, "trainset")))

            # Failed converter subprocess exit code 1
            out_fail = os.path.join(td, "out_fail_tool")
            fake_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr="boom")
            with mock.patch("prismclean.exporters.base.subprocess.run", return_value=fake_proc):
                with self.assertRaises(AudioConversionError):
                    RVCExporter(target_sr=40000).export(manifest_path, out_fail)
            self.assertFalse(os.path.exists(os.path.join(out_fail, "export_receipt.json")))
            self.assertFalse(os.path.exists(os.path.join(out_fail, "trainset")))

            # Truncated WAV output produced by a buggy converter -> rejected without publishing!
            out_trunc = os.path.join(td, "out_trunc")
            def _write_truncated_wav(cmd, **_kwargs):
                out_p = cmd[-1]
                # Write a valid 44-byte WAV header claiming 40000 frames, but only 10 bytes of data
                buf = io.BytesIO()
                with wave.open(buf, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(40000)
                    w.writeframes(b"\x00\x00" * 40000)
                with open(out_p, "wb") as f:
                    f.write(buf.getvalue()[:54])
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with mock.patch("prismclean.exporters.base.subprocess.run", side_effect=_write_truncated_wav):
                with self.assertRaises(AudioValidationError):
                    RVCExporter(target_sr=40000).export(manifest_path, out_trunc)
            self.assertFalse(os.path.exists(os.path.join(out_trunc, "export_receipt.json")))
            self.assertFalse(os.path.exists(os.path.join(out_trunc, "trainset")))

    def test_b06_b07_hardlinks_symlinks_and_empty_export(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir, run_dir, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)

            # Record original hashes of all source & cleaned files
            before_hashes = {}
            for rec in manifest.records:
                for p in (rec["output_path"], rec["metadata"]["source_path"]):
                    if p and os.path.isfile(p):
                        before_hashes[p] = compute_file_sha256(p)

            # B06: Refuse exporting into run_dir or raw_dir or symlinked output_dir
            with self.assertRaises(ExportError):
                SeedVCExporter(target_sr=44100).export(manifest_path, run_dir)
            with self.assertRaises(ExportError):
                SeedVCExporter(target_sr=44100).export(manifest_path, raw_dir)

            sym_out = os.path.join(td, "sym_out")
            os.symlink(run_dir, sym_out)
            with self.assertRaises(ExportError):
                SeedVCExporter(target_sr=44100).export(manifest_path, sym_out)

            # Hardlink trap inside target audio dir even with clean_target=True
            hl_out = os.path.join(td, "hl_out")
            os.makedirs(os.path.join(hl_out, "dataset"))
            src_a = os.path.join(raw_dir, "clean_0.wav")
            os.link(src_a, os.path.join(hl_out, "dataset", "trap.wav"))
            with self.assertRaises(ExportError):
                SeedVCExporter(target_sr=44100, clean_target=True).export(manifest_path, hl_out)

            # Verify ZERO source/run bytes changed
            for p, h in before_hashes.items():
                self.assertEqual(compute_file_sha256(p), h)

            # B07: Empty eligible dataset fails with ExportEmptyError and no receipt
            empty_run = os.path.join(td, "empty_run")
            empty_m = self._build_synthetic_manifest(
                empty_run, [("only_bad", 44100 * 2, 44100, "quarantine", 2)]
            )
            empty_out = os.path.join(td, "empty_out")
            with self.assertRaises(ExportEmptyError):
                SeedVCExporter(target_sr=44100).export(empty_m, empty_out)
            self.assertFalse(os.path.exists(os.path.join(empty_out, "export_receipt.json")))

            # B06: RVC ASCII sanitization collision guard (É_clip vs E_clip vs e\u0301_clip)
            nfd_run = os.path.join(td, "nfd_run")
            nfd_m = self._build_synthetic_manifest(
                nfd_run,
                [
                    ("\u00c9_clip", 40000 * 2, 40000, "repaired", 1),
                    ("E_clip", 40000 * 2, 40000, "repaired", 1),
                    ("e\u0301_clip", 40000 * 2, 40000, "repaired", 1),
                ],
            )
            nfd_out = os.path.join(td, "rvc_nfd_out")
            nfd_rcpt = RVCExporter(target_sr=40000).export(nfd_m, nfd_out)
            fnames = [it["filename"] for it in nfd_rcpt["exported"]]
            self.assertEqual(len(set(fn.lower() for fn in fnames)), 3)
            for fn in fnames:
                self.assertTrue(fn.isascii() and fn.endswith(".wav"))

    def test_b08_b09_promoted_antiphase_stereo_and_review_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            _, run_dir, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            store = ReviewOverrideStore(manifest)

            anti_rec = [r for r in manifest.records if r["source"] == "bad_antiphase.wav"][0]
            clean_rec = [r for r in manifest.records if r["source"] == "clean_0.wav"][0]
            self.assertEqual(anti_rec["status"], "quarantine")
            self.assertEqual(clean_rec["status"], "repaired")

            # Promote anti-phase quarantine -> keep, and reject clean_0 -> quarantine
            store.update(anti_rec["id"], "keep", note="promote test")
            store.update(clean_rec["id"], "quarantine", note="reject test")

            # B08: Default refuse_unsafe MUST refuse anti-phase stereo promotion!
            with self.assertRaises(AudioValidationError):
                SeedVCExporter(target_sr=44100, promoted_stereo_policy="refuse_unsafe").export(
                    manifest_path, os.path.join(td, "out_refuse")
                )

            # B08: Even explicit 'mid' MUST fail post-conversion silence check (L + (-L) == 0)!
            with self.assertRaises(AudioValidationError):
                SeedVCExporter(target_sr=44100, promoted_stereo_policy="mid").export(
                    manifest_path, os.path.join(td, "out_mid")
                )

            # B08 & B09: Explicit 'left' channel succeeds cleanly, honors both overrides!
            out_left = os.path.join(td, "out_left")
            rcpt = SeedVCExporter(target_sr=44100, promoted_stereo_policy="left").export(manifest_path, out_left)
            exported_ids = {it["id"] for it in rcpt["exported"]}
            quar_ids = {it["id"] for it in rcpt["excluded_quarantined"]}
            self.assertIn(anti_rec["id"], exported_ids)
            self.assertIn(clean_rec["id"], quar_ids)
            self.assertNotIn(clean_rec["id"], exported_ids)
            # Promoted WAV must be genuinely audible (not silent!)
            anti_item = [it for it in rcpt["exported"] if it["id"] == anti_rec["id"]][0]
            self.assertGreater(anti_item["rms_db"], -25.0)
            self.assertTrue(anti_item["promoted_from_quarantine"])

            # --no-overrides ignores review_overrides.json
            out_no_ovr = os.path.join(td, "out_no_ovr")
            rcpt2 = SeedVCExporter(target_sr=44100, use_overrides=False).export(manifest_path, out_no_ovr)
            self.assertIn(clean_rec["id"], {it["id"] for it in rcpt2["exported"]})
            self.assertNotIn(anti_rec["id"], {it["id"] for it in rcpt2["exported"]})

    def test_b10_b11_f5_transcripts_guards_unicode_roundtrip_and_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            ids = [r["id"] for r in manifest.records]

            # B10: Missing transcripts refused
            with self.assertRaises(TranscriptValidationError):
                F5TTSExporter().export(manifest_path, os.path.join(td, "f5_no_tx"))

            # B10: Template mode creates unmistakably non-runnable TSV only (NO metadata.csv)
            tpl_out = os.path.join(td, "f5_tpl")
            tpl_rcpt = F5TTSExporter(emit_template=True).export(manifest_path, tpl_out)
            self.assertFalse(tpl_rcpt["runnable"])
            self.assertTrue(os.path.isfile(os.path.join(tpl_out, F5_TEMPLATE_FILENAME)))
            self.assertFalse(os.path.exists(os.path.join(tpl_out, "metadata.csv")))

            # B10: Duplicate JSON key refused
            dup_json = os.path.join(td, "dup.json")
            with open(dup_json, "w", encoding="utf-8") as f:
                f.write(f'{{"{ids[0]}": "One", "{ids[0]}": "Two"}}')
            with self.assertRaises(TranscriptValidationError):
                F5TTSExporter(transcripts_path=dup_json).export(manifest_path, os.path.join(td, "f5_dup"))

            # B10: Blank & placeholder text refused
            bad_tx = os.path.join(td, "bad.json")
            with open(bad_tx, "w", encoding="utf-8") as f:
                json.dump({ids[0]: "TODO", ids[1]: "Ok", ids[2]: "Ok 2", ids[3]: "Ok 3"}, f)
            with self.assertRaises(TranscriptValidationError):
                F5TTSExporter(transcripts_path=bad_tx).export(manifest_path, os.path.join(td, "f5_ph"))

            # B10: Whole-source transcript copied across multiple slices from the same source -> refused unless opted in
            same_src_run = os.path.join(td, "same_src_run")
            same_src_m = self._build_synthetic_manifest(
                same_src_run,
                [("song_slice_001", 24000 * 2, 24000, "repaired", 1), ("song_slice_002", 24000 * 2, 24000, "repaired", 1)],
            )
            with open(same_src_m, "r", encoding="utf-8") as f:
                sm_data = json.load(f)
            sm_data["records"][0]["source"] = "full_song.wav"
            sm_data["records"][1]["source"] = "full_song.wav"
            with open(same_src_m, "w", encoding="utf-8") as f:
                json.dump(sm_data, f)
            copy_tx = os.path.join(td, "copy_tx.json")
            with open(copy_tx, "w", encoding="utf-8") as f:
                json.dump({"song_slice_001": "Same full transcript.", "song_slice_002": "Same full transcript."}, f)
            with self.assertRaises(TranscriptValidationError):
                F5TTSExporter(transcripts_path=copy_tx).export(same_src_m, os.path.join(td, "f5_copy_refuse"))
            rcpt_allow = F5TTSExporter(
                transcripts_path=copy_tx, allow_duplicate_transcripts=True
            ).export(same_src_m, os.path.join(td, "f5_copy_allow"))
            self.assertEqual(rcpt_allow["counts"]["exported"], 2)

            # B11: Quoted pipes, quotes, Chinese + Unicode punctuation round-trip & relocation!
            good_tx = os.path.join(td, "good.json")
            tx_payload = {
                ids[0]: 'Hello | "quoted" pipe, world!',
                ids[1]: "你好，这是中文测试！包含「引号」与竖线|。",
                ids[2]: "Café résumé — naïve façade.",
                ids[3]: "Fourth distinct utterance for F5-TTS.",
            }
            with open(good_tx, "w", encoding="utf-8") as f:
                json.dump(tx_payload, f, ensure_ascii=False)

            f5_out = os.path.join(td, "f5_runnable")
            rcpt = F5TTSExporter(transcripts_path=good_tx).export(manifest_path, f5_out)
            self.assertTrue(rcpt["runnable"])
            parsed = parse_f5_metadata_csv(os.path.join(f5_out, "metadata.csv"))
            self.assertEqual(len(parsed), 4)
            for (audio_posix, text), rid in zip(parsed, ids):
                self.assertTrue(os.path.isabs(audio_posix))
                self.assertTrue(os.path.isfile(audio_posix))
                self.assertEqual(text, tx_payload[rid])

            # Relocate entire dataset folder & verify regenerate_f5_metadata updates absolute paths cleanly
            moved_dir = os.path.join(td, "moved_f5_dataset")
            shutil.move(f5_out, moved_dir)
            reloc = regenerate_f5_metadata(moved_dir)
            self.assertEqual(reloc["updated_rows"], 4)
            reparsed = parse_f5_metadata_csv(os.path.join(moved_dir, "metadata.csv"))
            for (audio_posix, text), rid in zip(reparsed, ids):
                self.assertTrue(audio_posix.startswith(os.path.realpath(moved_dir)) or os.path.isfile(audio_posix))
                self.assertTrue(os.path.isfile(audio_posix))
                self.assertEqual(text, tx_payload[rid])

    def test_b12_b13_malformed_manifest_and_repeated_export_determinism(self):
        with tempfile.TemporaryDirectory() as td:
            # B12: Malformed JSON & duplicate record IDs
            bad_m = os.path.join(td, "bad_manifest.json")
            with open(bad_m, "w") as f:
                f.write("{broken json")
            with self.assertRaises(ManifestError):
                SeedVCExporter().export(bad_m, os.path.join(td, "out_bad"))

            dup_m = os.path.join(td, "dup_manifest.json")
            with open(dup_m, "w") as f:
                json.dump(
                    {
                        "records": [
                            {"id": "same", "status": "repaired", "metadata": {}},
                            {"id": "same", "status": "repaired", "metadata": {}},
                        ]
                    },
                    f,
                )
            with self.assertRaises(ManifestError):
                SeedVCExporter().export(dup_m, os.path.join(td, "out_dup"))

            # B12: Missing WAV artifact on disk -> deterministic AudioValidationError, no partial export
            miss_run = os.path.join(td, "miss_run")
            miss_m = self._build_synthetic_manifest(
                miss_run, [("ghost_slice", 44100 * 2, 44100, "repaired", 1)]
            )
            os.unlink(os.path.join(miss_run, "cleaned", "ghost_slice.wav"))
            miss_out = os.path.join(td, "out_miss")
            with self.assertRaises(AudioValidationError):
                SeedVCExporter(target_sr=44100).export(miss_m, miss_out)
            self.assertFalse(os.path.exists(os.path.join(miss_out, "export_receipt.json")))

            # B13 + CLI export round-trip: Repeated identical export produces deterministic filenames & accounting
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)
            out_r = os.path.join(td, "rvc_det")
            r1 = RVCExporter(target_sr=40000, clean_target=True).export(manifest_path, out_r)
            r2 = RVCExporter(target_sr=40000, clean_target=True).export(manifest_path, out_r)
            self.assertEqual(
                [(i["id"], i["filename"], i["sha256"]) for i in r1["exported"]],
                [(i["id"], i["filename"], i["sha256"]) for i in r2["exported"]],
            )
            c = r2["counts"]
            self.assertEqual(
                c["exported"] + c["excluded_quarantined"] + c["skipped_duration"],
                c["total_manifest_records"],
            )

            # CLI smoke checks for export subcommand & invalid cross-format flags
            cli_out = os.path.join(td, "cli_seedvc")
            self.assertEqual(cli_main(["export", manifest_path, "--format", "seed-vc", "--out", cli_out]), 0)
            self.assertTrue(os.path.isfile(os.path.join(cli_out, "export_receipt.json")))
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(["export", manifest_path, "--format", "rvc", "--out", cli_out, "--emit-template"])
            self.assertEqual(ctx.exception.code, 2)


class TestSectionCStudio(unittest.TestCase):
    """Adversarial suite C01-C12 for PrismClean Studio Web Audit UI."""

    def _start_server(self, run_dir: str, **kwargs):
        server = create_studio_server(run_dir, host="127.0.0.1", port=0, **kwargs)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, port, thread

    def _req(self, port: int, method: str, path: str, *, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        hdrs = dict(headers or {})
        if "Host" not in hdrs:
            hdrs["Host"] = f"127.0.0.1:{port}"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        out_headers = dict(resp.getheaders())
        conn.close()
        return resp.status, out_headers, data

    def test_c01_c03_c05_48khz_timeline_boundaries_and_rfc9110_ranges(self):
        # C01: 48 kHz source analyzed at 44.1 kHz
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            run_dir = os.path.join(td, "run")
            os.makedirs(raw_dir)
            # 1s silence + 3s tone + 0.8s silence @ 48000 Hz
            sr_in = 48000
            n_sil1 = int(1.0 * sr_in)
            n_act = int(3.0 * sr_in)
            n_sil2 = int(0.8 * sr_in)
            sig_48 = np.concatenate(
                [
                    np.zeros(n_sil1, dtype=np.float32),
                    _synth_formant_voice(3.0, sr_in, f0=240.0, phase_seed=5),
                    np.zeros(n_sil2, dtype=np.float32),
                ]
            )
            src_48_path = os.path.join(raw_dir, "src_48k.wav")
            _write_wav(src_48_path, sig_48, sr_in)
            for i in range(4):
                _write_wav(
                    os.path.join(raw_dir, f"ref_{i}.wav"),
                    _synth_formant_voice(3.0, 44100, f0=220.0 + i * 10.0, phase_seed=i),
                    44100,
                )

            adapter = AudioVocalAdapter(target_sr=44100, min_slice_sec=2.0, max_slice_sec=6.0)
            PrismCleanPipeline(adapter, PrismCleanNet(epochs=50, seed=42)).run(raw_dir, run_dir)

            server, port, _ = self._start_server(run_dir, allowed_source_roots=[raw_dir])
            try:
                st, _, body = self._req(port, "GET", "/api/state")
                self.assertEqual(st, 200)
                state = json.loads(body.decode("utf-8"))
                rec = [r for r in state["records"] if r["source"] == "src_48k.wav"][0]
                rid = rec["id"]

                # C03: Waveform & boundary coordinates
                st_wf, _, wf_body = self._req(port, "GET", f"/api/waveform/{rid}")
                self.assertEqual(st_wf, 200)
                wf = json.loads(wf_body.decode("utf-8"))
                self.assertEqual(wf["before_status"], "ok")
                self.assertEqual(wf["sample_rate"], 44100)
                self.assertEqual(wf["boundaries"]["raw_length_samp"], wf["boundaries"]["raw_end_samp"] - wf["boundaries"]["raw_start_samp"])

                # C01: Streamed Before WAV matches exact decoded 44.1 kHz timeline interval!
                st_b, hdr_b, before_wav = self._req(port, "GET", f"/api/audio/{rid}/before")
                self.assertEqual(st_b, 200)
                self.assertEqual(hdr_b.get("Accept-Ranges"), "bytes")
                with wave.open(io.BytesIO(before_wav), "rb") as w:
                    self.assertEqual(w.getframerate(), 44100)
                    self.assertEqual(w.getnframes(), wf["boundaries"]["raw_length_samp"])
                # Verify audible energy matches decoded slice
                dec_44, _ = _decode_to_stereo_float(src_48_path, target_sr=44100)
                expected_slice = dec_44[wf["boundaries"]["raw_start_samp"] : wf["boundaries"]["raw_end_samp"]]
                with wave.open(io.BytesIO(before_wav), "rb") as w:
                    got_pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2) / 32767.0
                np.testing.assert_allclose(got_pcm, expected_slice, atol=2e-3)

                # C05: RFC 9110 Range tests (206 closed, open-ended, suffix, 416 unsatisfiable, HEAD)
                total = len(before_wav)
                st_r1, h1, b1 = self._req(port, "GET", f"/api/audio/{rid}/before", headers={"Range": "bytes=0-99"})
                self.assertEqual(st_r1, 206)
                self.assertEqual(h1["Content-Range"], f"bytes 0-99/{total}")
                self.assertEqual(b1, before_wav[:100])

                st_r2, h2, b2 = self._req(port, "GET", f"/api/audio/{rid}/before", headers={"Range": f"bytes={total - 50}-"})
                self.assertEqual(st_r2, 206)
                self.assertEqual(b2, before_wav[total - 50 :])

                st_r3, h3, b3 = self._req(port, "GET", f"/api/audio/{rid}/before", headers={"Range": "bytes=-64"})
                self.assertEqual(st_r3, 206)
                self.assertEqual(b3, before_wav[-64:])

                st_416, h416, _ = self._req(port, "GET", f"/api/audio/{rid}/before", headers={"Range": f"bytes={total + 10}-"})
                self.assertEqual(st_416, 416)
                self.assertEqual(h416["Content-Range"], f"bytes */{total}")

                st_416b, _, _ = self._req(port, "GET", f"/api/audio/{rid}/before", headers={"Range": "bytes=-0"})
                self.assertEqual(st_416b, 416)

                st_head, h_head, b_head = self._req(port, "HEAD", f"/api/audio/{rid}/after")
                self.assertEqual(st_head, 200)
                self.assertEqual(b_head, b"")
                self.assertGreater(int(h_head["Content-Length"]), 44)
            finally:
                server.shutdown()
                server.server_close()

            # C03 extra: Verify --no-trim & quarantine preserved stereo metadata in Studio waveform API
            _, no_trim_run, _ = _create_sample_run(
                os.path.join(td, "nt"), sr=44100, include_antiphase=True, trim_edges=False, n_clean=4
            )
            srv_nt, port_nt, _ = self._start_server(no_trim_run)
            try:
                _, _, b_nt = self._req(port_nt, "GET", "/api/state")
                st_nt = json.loads(b_nt.decode("utf-8"))
                q_rec = [r for r in st_nt["records"] if r["source"] == "bad_antiphase.wav"][0]
                c_rec = [r for r in st_nt["records"] if r["source"] == "clean_0.wav"][0]

                _, _, wf_q_b = self._req(port_nt, "GET", f"/api/waveform/{q_rec['id']}")
                wf_q = json.loads(wf_q_b.decode("utf-8"))
                self.assertTrue(wf_q["quarantine_preserved_stereo"])
                self.assertEqual(wf_q["after_channels"], 2)

                _, _, wf_c_b = self._req(port_nt, "GET", f"/api/waveform/{c_rec['id']}")
                wf_c = json.loads(wf_c_b.decode("utf-8"))
                self.assertFalse(wf_c["boundaries"]["trimmed"])
                self.assertEqual(wf_c["boundaries"]["trim_head_samp"], 0)
                self.assertEqual(wf_c["boundaries"]["trim_tail_samp"], 0)
            finally:
                srv_nt.shutdown()
                srv_nt.server_close()

    def test_c02_non_wav_source_with_nonzero_offset(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            run_dir = os.path.join(td, "run")
            os.makedirs(raw_dir)
            sr = 44100
            # Leading 1.2s silence + 2.8s tone so raw_start_samp > 0
            sig = np.concatenate([np.zeros(int(1.2 * sr), dtype=np.float32), _synth_formant_voice(2.8, sr, f0=260.0)])
            tmp_wav = os.path.join(td, "src.wav")
            _write_wav(tmp_wav, sig, sr)

            encoded_name = None
            if shutil.which("afconvert"):
                m4a_path = os.path.join(raw_dir, "offset_clip.m4a")
                res = subprocess.run(
                    ["afconvert", "-f", "m4af", "-d", "aac", tmp_wav, m4a_path],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0 and os.path.isfile(m4a_path):
                    encoded_name = "offset_clip.m4a"
            if encoded_name is None and shutil.which("ffmpeg"):
                flac_path = os.path.join(raw_dir, "offset_clip.flac")
                res = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", tmp_wav, flac_path],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0 and os.path.isfile(flac_path):
                    encoded_name = "offset_clip.flac"
            if encoded_name is None:
                self.skipTest("Neither working afconvert nor ffmpeg available to create compressed audio fixture")

            for i in range(4):
                _write_wav(os.path.join(raw_dir, f"ref_{i}.wav"), _synth_formant_voice(2.8, sr, f0=230.0 + i * 10.0), sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            PrismCleanPipeline(adapter, PrismCleanNet(epochs=50, seed=42)).run(raw_dir, run_dir)
            server, port, _ = self._start_server(run_dir, allowed_source_roots=[raw_dir])
            try:
                _, _, body = self._req(port, "GET", "/api/state")
                state = json.loads(body.decode("utf-8"))
                rec = [r for r in state["records"] if r["source"] == encoded_name][0]
                self.assertGreater(rec["metadata"]["raw_start_samp"], int(0.8 * sr))
                st, _, wav_b = self._req(port, "GET", f"/api/audio/{rec['id']}/before")
                self.assertEqual(st, 200)
                with wave.open(io.BytesIO(wav_b), "rb") as w:
                    self.assertEqual(w.getnframes(), rec["metadata"]["raw_end_samp"] - rec["metadata"]["raw_start_samp"])
            finally:
                server.shutdown()
                server.server_close()

    def test_c04_missing_and_replaced_source_detection(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir, run_dir, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            rec0 = manifest.records[0]
            rec1 = manifest.records[1]

            # Delete source 0; modify source 1 in place
            os.unlink(rec0["metadata"]["source_path"])
            _write_wav(rec1["metadata"]["source_path"], _synth_formant_voice(3.0, 44100, f0=600.0, phase_seed=77), 44100)

            server, port, _ = self._start_server(run_dir, allowed_source_roots=[raw_dir])
            try:
                st0, _, _ = self._req(port, "GET", f"/api/audio/{rec0['id']}/before")
                self.assertEqual(st0, 404)
                st0_after, _, _ = self._req(port, "GET", f"/api/audio/{rec0['id']}/after")
                self.assertEqual(st0_after, 200)

                st1, _, b1 = self._req(port, "GET", f"/api/audio/{rec1['id']}/before")
                self.assertEqual(st1, 409)
                self.assertEqual(json.loads(b1.decode("utf-8"))["before_status"], "stale_source")
                st1_after, _, _ = self._req(port, "GET", f"/api/audio/{rec1['id']}/after")
                self.assertEqual(st1_after, 200)
            finally:
                server.shutdown()
                server.server_close()

    def test_c06_c07_c08_security_traversal_xss_csrf_origin_host(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir, run_dir, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)

            # Create a secret file outside run_dir & tamper manifest to test confinement
            secret_file = os.path.join(td, "secret.txt")
            with open(secret_file, "w") as f:
                f.write("TOP_SECRET_DATA")
            secret_wav_outside = os.path.join(td, "outside_secret.wav")
            _write_wav(secret_wav_outside, _synth_formant_voice(2.0, 44100), 44100)

            # Plant a symlink inside cleaned/ escaping to secret_file & XSS payload in record reasons
            sym_escape = os.path.join(run_dir, "cleaned", "escape.wav")
            os.symlink(secret_file, sym_escape)
            with open(manifest_path, "r", encoding="utf-8") as f:
                mdata = json.load(f)
            mdata["records"][0]["reasons"] = ['<script>alert("xss")</script>']
            mdata["records"].append(
                {
                    "id": "malicious_after",
                    "source": '<img src=x onerror=alert(1)>.wav',
                    "status": "repaired",
                    "quality_score": 50.0,
                    "anomaly_score": 0.2,
                    "reasons": [],
                    "repair_notes": [],
                    "output_path": sym_escape,
                    "metadata": {
                        "source_path": secret_wav_outside,
                        "sample_rate": 44100,
                        "raw_start_samp": 0,
                        "raw_end_samp": 44100,
                    },
                    "features": {},
                }
            )
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(mdata, f)

            server, port, _ = self._start_server(run_dir, allowed_source_roots=[raw_dir])
            try:
                # C06: Traversal IDs & symlink escape & out-of-root source all blocked
                for bad_path in (
                    "/api/audio/..%2F..%2Fetc%2Fpasswd/after",
                    "/api/audio/../../secret.txt/after",
                ):
                    st, _, _ = self._req(port, "GET", bad_path)
                    self.assertIn(st, (400, 403, 404))

                st_esc, _, b_esc = self._req(port, "GET", "/api/audio/malicious_after/after")
                self.assertEqual(st_esc, 403)
                self.assertNotIn(b"TOP_SECRET_DATA", b_esc)

                st_src, _, _ = self._req(port, "GET", "/api/audio/malicious_after/before")
                self.assertEqual(st_src, 403)

                # C07: HTML page has zero innerHTML sinks & zero unescaped manifest payload
                st_html, h_html, html_b = self._req(port, "GET", "/")
                self.assertEqual(st_html, 200)
                self.assertNotIn("Access-Control-Allow-Origin", h_html)
                self.assertNotIn(b"innerHTML", html_b)
                self.assertNotIn(b'<script>alert("xss")</script>', html_b)

                # C08: Bad Host, Cross-Origin POST, Sec-Fetch-Site, missing/bad CSRF token
                rec_id = mdata["records"][0]["id"]
                payload = json.dumps({"record_id": rec_id, "decision": "quarantine", "expected_revision": 0}).encode("utf-8")
                token = server.context.csrf_token

                st_host, _, _ = self._req(port, "GET", "/api/state", headers={"Host": "evil.example:8765"})
                self.assertEqual(st_host, 403)

                st_orig, _, _ = self._req(
                    port, "POST", "/api/review",
                    headers={"Origin": "https://evil.example", "X-PrismClean-Token": token, "Content-Type": "application/json"},
                    body=payload,
                )
                self.assertEqual(st_orig, 403)

                st_sfs, _, _ = self._req(
                    port, "POST", "/api/review",
                    headers={"Sec-Fetch-Site": "cross-site", "X-PrismClean-Token": token, "Content-Type": "application/json"},
                    body=payload,
                )
                self.assertEqual(st_sfs, 403)

                st_notok, _, _ = self._req(
                    port, "POST", "/api/review",
                    headers={"Content-Type": "application/json"},
                    body=payload,
                )
                self.assertEqual(st_notok, 403)

                # None of the blocked POSTs mutated review_overrides.json
                self.assertFalse(os.path.exists(os.path.join(run_dir, "review_overrides.json")))
            finally:
                server.shutdown()
                server.server_close()

    def test_c09_c10_c11_c12_concurrency_persistence_stale_manifest_and_bounded_cache(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir, run_dir, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=True, n_clean=4)
            server, port, _ = self._start_server(run_dir, allowed_source_roots=[raw_dir], decode_cache_bytes=1200000)
            try:
                _, _, body = self._req(port, "GET", "/api/state")
                state = json.loads(body.decode("utf-8"))
                rec0 = state["records"][0]["id"]
                rec1 = state["records"][1]["id"]
                token = server.context.csrf_token

                # C09: Optimistic concurrency — first tab saves rev 0 -> rev 1; stale tab sending rev 0 gets 409!
                p1 = json.dumps({"record_id": rec0, "decision": "quarantine", "note": "tab1", "expected_revision": 0}).encode("utf-8")
                st1, _, b1 = self._req(port, "POST", "/api/review", headers={"X-PrismClean-Token": token, "Content-Type": "application/json"}, body=p1)
                self.assertEqual(st1, 200)
                self.assertEqual(json.loads(b1.decode("utf-8"))["revision"], 1)

                p_stale = json.dumps({"record_id": rec1, "decision": "quarantine", "note": "stale", "expected_revision": 0}).encode("utf-8")
                st_conflict, _, _ = self._req(port, "POST", "/api/review", headers={"X-PrismClean-Token": token, "Content-Type": "application/json"}, body=p_stale)
                self.assertEqual(st_conflict, 409)

                # Concurrent writes without expected_revision serialize cleanly under lock
                errors = []
                def _worker(rid: str, dec: str):
                    p = json.dumps({"record_id": rid, "decision": dec}).encode("utf-8")
                    s, _, _ = self._req(port, "POST", "/api/review", headers={"X-PrismClean-Token": token, "Content-Type": "application/json"}, body=p)
                    if s != 200:
                        errors.append(s)

                t1 = threading.Thread(target=_worker, args=(rec0, "quarantine"))
                t2 = threading.Thread(target=_worker, args=(rec1, "keep"))
                t1.start(); t2.start(); t1.join(); t2.join()
                self.assertEqual(errors, [])

                # C12: Repeated Before fetches stay within bounded LRU memory
                for rec in state["records"]:
                    self._req(port, "GET", f"/api/audio/{rec['id']}/before", headers={"Range": "bytes=0-1023"})
                self.assertLessEqual(server.context.decode_cache.total_bytes, 1200000)
            finally:
                server.shutdown()
                server.server_close()

            # C10: Restart Studio & rerun exporter -> overrides persist identically
            server2, port2, _ = self._start_server(run_dir)
            try:
                _, _, body2 = self._req(port2, "GET", "/api/state")
                state2 = json.loads(body2.decode("utf-8"))
                by_id = {r["id"]: r for r in state2["records"]}
                self.assertEqual(by_id[rec0]["effective_status"], "quarantine")
            finally:
                server2.shutdown()
                server2.server_close()

            rcpt = SeedVCExporter(target_sr=44100).export(manifest_path, os.path.join(td, "exp_after_studio"))
            self.assertNotIn(rec0, {it["id"] for it in rcpt["exported"]})

            # C11: Replace manifest.json -> stale overrides MUST NOT transfer on Studio restart or export!
            with open(manifest_path, "r", encoding="utf-8") as f:
                m_new = json.load(f)
            m_new["mean_quality"] = 99.99  # Mutate manifest bytes
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(m_new, f)

            with self.assertRaises(ReviewOverrideError):
                create_studio_server(run_dir, host="127.0.0.1", port=0)
            with self.assertRaises(ReviewOverrideError):
                SeedVCExporter(target_sr=44100).export(manifest_path, os.path.join(td, "exp_stale"))


class TestCodexAuditRegressions(unittest.TestCase):
    """Dedicated regressions for all 7 defects caught in Codex Round 2 audit (P0 + P1-01..P1-06)."""

    def test_p0_hardlink_non_wav_outputs_refuse_overwrite(self):
        """P0: Hardlinked manifest.json, model .npz, or report.html must never truncate source audio."""
        sr = 44100
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            os.makedirs(raw_dir)
            src_paths = []
            for i in range(4):
                p = os.path.join(raw_dir, f"src_{i}.wav")
                _write_wav(p, _synth_formant_voice(2.8, sr, f0=220.0 + i * 15.0, phase_seed=i), sr)
                src_paths.append(p)
            orig_hashes = {p: compute_file_sha256(p) for p in src_paths}

            for bad_name in ("manifest.json", "prismclean_audio_vocal.npz", "report.html"):
                out_dir = os.path.join(td, f"out_{bad_name.replace('.', '_')}")
                os.makedirs(out_dir)
                os.link(src_paths[0], os.path.join(out_dir, bad_name))
                adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
                pipe = PrismCleanPipeline(adapter, PrismCleanNet(epochs=30, seed=42))
                with self.assertRaises(ValueError):
                    pipe.run(raw_dir, out_dir)
                self.assertEqual(compute_file_sha256(src_paths[0]), orig_hashes[src_paths[0]])

            # Direct write_html_report hardlink guard
            clean_out = os.path.join(td, "clean_ok")
            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            summary = PrismCleanPipeline(adapter, PrismCleanNet(epochs=30, seed=42)).run(raw_dir, clean_out)
            bad_report = os.path.join(td, "hardlink_report.html")
            os.link(src_paths[1], bad_report)
            with self.assertRaises(ValueError):
                write_html_report(summary, bad_report)
            self.assertEqual(compute_file_sha256(src_paths[1]), orig_hashes[src_paths[1]])

    def test_p1_01_relative_output_paths_readme_quickstart(self):
        """P1-01: Literal README relative CLI paths (--out ./outputs/run_01) must work across all 3 exporters."""
        sr = 44100
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw_audio")
            os.makedirs(raw_dir)
            for i in range(4):
                _write_wav(
                    os.path.join(raw_dir, f"clip_{i}.wav"),
                    _synth_formant_voice(2.8, sr, f0=220.0 + i * 15.0, phase_seed=i),
                    sr,
                )

            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                rc = cli_main(
                    ["clean", "./raw_audio", "--out", "./outputs/run_01", "--min-slice", "2.0", "--max-slice", "6.0", "--epochs", "40"]
                )
                self.assertEqual(rc, 0)
                with open("./outputs/run_01/manifest.json", "r", encoding="utf-8") as f:
                    m = json.load(f)
                for rec in m["records"]:
                    self.assertTrue(rec["artifact_relpath"].startswith(("cleaned/", "quarantine/")))
                    self.assertTrue(os.path.isabs(rec["output_path"]))

                self.assertEqual(
                    cli_main(["export", "./outputs/run_01", "--format", "seed-vc", "--sr", "44100", "--out", "./exports/seed_vc"]),
                    0,
                )
                self.assertEqual(
                    cli_main(["export", "./outputs/run_01", "--format", "rvc", "--sr", "40000", "--out", "./exports/rvc"]),
                    0,
                )
                tx = {r["id"]: f"Utterance number {i}." for i, r in enumerate(m["records"])}
                with open("./tx.json", "w", encoding="utf-8") as f:
                    json.dump(tx, f)
                self.assertEqual(
                    cli_main(["export", "./outputs/run_01", "--format", "f5-tts", "--transcripts", "./tx.json", "--out", "./exports/f5_tts"]),
                    0,
                )

                # Legacy relative output_path without artifact_relpath also resolves cleanly
                legacy_rec = {
                    "id": m["records"][0]["id"],
                    "status": "repaired",
                    "output_path": f"./outputs/run_01/cleaned/{m['records'][0]['id']}.wav",
                }
                st, resolved = resolve_record_artifact_path(legacy_rec, "./outputs/run_01")
                self.assertEqual(st, "ok")
                self.assertTrue(resolved and os.path.isfile(resolved))
            finally:
                os.chdir(old_cwd)

    def test_p1_02_studio_untrusted_manifest_input_root_and_symlink_cleaned(self):
        """P1-02: Studio must never trust manifest input_root and must reject symlinked cleaned/ dir."""
        with tempfile.TemporaryDirectory() as td:
            private_dir = os.path.join(td, "private")
            os.makedirs(private_dir)
            priv_wav = os.path.join(private_dir, "voice.wav")
            _write_wav(priv_wav, _synth_formant_voice(2.0, 44100), 44100)

            run_dir = os.path.join(td, "untrusted_run")
            os.makedirs(run_dir)
            # Symlinked cleaned/ escaping run_dir -> private_dir
            os.symlink(private_dir, os.path.join(run_dir, "cleaned"))
            os.makedirs(os.path.join(run_dir, "quarantine"))

            manifest_path = os.path.join(run_dir, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "domain": "audio_vocal",
                        "input_root": private_dir,  # Attacker-controlled!
                        "records": [
                            {
                                "id": "voice",
                                "source": "voice.wav",
                                "status": "repaired",
                                "quality_score": 90.0,
                                "anomaly_score": 0.1,
                                "reasons": [],
                                "repair_notes": [],
                                "output_path": os.path.join(run_dir, "cleaned", "voice.wav"),
                                "metadata": {
                                    "source_path": priv_wav,  # No source_sha256!
                                    "sample_rate": 44100,
                                    "raw_start_samp": 0,
                                    "raw_end_samp": 44100,
                                },
                                "features": {},
                            }
                        ],
                    },
                    f,
                )

            # Default Studio (no --source-root): MUST refuse both Before and symlinked cleaned/ After!
            srv = create_studio_server(run_dir, host="127.0.0.1", port=0)
            try:
                st_before, real_src, _ = srv.context.validate_before_source("voice")
                self.assertEqual(st_before, "unauthorized_source")
                self.assertIsNone(real_src)

                st_after, real_after = srv.context.resolve_after_audio_path("voice")
                self.assertEqual(st_after, "disallowed")
                self.assertIsNone(real_after)
            finally:
                srv.server_close()

            # Exporter must also refuse symlinked cleaned/ dir!
            with self.assertRaises(AudioValidationError):
                SeedVCExporter(target_sr=44100).export(manifest_path, os.path.join(td, "exp_sym"))

    def test_p1_03_transactional_publish_rollback_on_metadata_and_receipt_failure(self):
        """P1-03: Failure publishing metadata.csv or export_receipt.json must roll back wavs/ and restore prior export."""
        with tempfile.TemporaryDirectory() as td:
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            ids = [r["id"] for r in manifest.records]
            tx1 = os.path.join(td, "tx1.json")
            tx2 = os.path.join(td, "tx2.json")
            with open(tx1, "w", encoding="utf-8") as f:
                json.dump({rid: f"First version {i}." for i, rid in enumerate(ids)}, f)
            with open(tx2, "w", encoding="utf-8") as f:
                json.dump({rid: f"Second version {i}." for i, rid in enumerate(ids)}, f)

            # Case 1: Fresh output where metadata.csv is an existing directory -> wavs/ must NOT be published
            bad_out = os.path.join(td, "f5_meta_is_dir")
            os.makedirs(os.path.join(bad_out, "metadata.csv"))
            with self.assertRaises(ExportError):
                F5TTSExporter(transcripts_path=tx1).export(manifest_path, bad_out)
            self.assertFalse(os.path.exists(os.path.join(bad_out, "wavs")))
            self.assertFalse(os.path.exists(os.path.join(bad_out, "export_receipt.json")))

            # Case 2: Existing valid F5 export + clean_target=True; inject failures at EVERY
            # exact final publication destination (wavs/, metadata.csv, export_receipt.json)
            # AND post_commit_check, verifying byte-for-byte restoration and zero stranded backups.
            good_out = os.path.join(td, "f5_tx_rollback")
            F5TTSExporter(transcripts_path=tx1).export(manifest_path, good_out)
            final_wavs = os.path.abspath(os.path.join(good_out, "wavs"))
            final_csv = os.path.abspath(os.path.join(good_out, "metadata.csv"))
            final_rcpt = os.path.abspath(os.path.join(good_out, "export_receipt.json"))

            with open(final_csv, "rb") as f:
                orig_csv = f.read()
            with open(final_rcpt, "rb") as f:
                orig_rcpt = f.read()
            orig_wav_hashes = {
                fn: compute_file_sha256(os.path.join(final_wavs, fn))
                for fn in sorted(os.listdir(final_wavs))
            }

            real_replace = os.replace
            for label, target_dst in (
                ("wavs_dir", final_wavs),
                ("metadata_csv", final_csv),
                ("export_receipt", final_rcpt),
            ):
                fault_hits = []

                def _fail_exact_target(src, dst, _target=target_dst, _hits=fault_hits):
                    # Fail ONLY when committing staged -> exact final target (never during staging or rollback restore!)
                    if (
                        os.path.abspath(dst) == _target
                        and ".prismclean_bak_" not in os.path.basename(src)
                    ):
                        _hits.append((src, dst))
                        raise OSError(f"Simulated commit failure on {label}")
                    return real_replace(src, dst)

                with mock.patch("prismclean.exporters.base.os.replace", side_effect=_fail_exact_target):
                    with self.assertRaises(OSError):
                        F5TTSExporter(transcripts_path=tx2, clean_target=True).export(manifest_path, good_out)

                self.assertEqual(len(fault_hits), 1, f"Fault injector did not trigger on {label}")
                with open(final_csv, "rb") as f:
                    self.assertEqual(f.read(), orig_csv, f"metadata.csv not restored after {label} failure")
                with open(final_rcpt, "rb") as f:
                    self.assertEqual(f.read(), orig_rcpt, f"export_receipt.json not restored after {label} failure")
                cur_wav_hashes = {
                    fn: compute_file_sha256(os.path.join(final_wavs, fn))
                    for fn in sorted(os.listdir(final_wavs))
                }
                self.assertEqual(cur_wav_hashes, orig_wav_hashes, f"wavs/ not restored after {label} failure")
                leftovers = [e for e in os.listdir(good_out) if e.startswith(".prismclean_")]
                self.assertEqual(leftovers, [], f"Stranded backup/staging artifacts after {label}: {leftovers}")

            # Also verify rollback when post_commit_check() fails after all 3 files swapped
            orig_parse = parse_f5_metadata_csv
            parse_calls = [0]

            def _fail_post_commit_parse(path):
                parse_calls[0] += 1
                if os.path.abspath(path) == final_csv:
                    raise ExportError("Simulated post-commit verification failure")
                return orig_parse(path)

            with mock.patch("prismclean.exporters.f5_tts.parse_f5_metadata_csv", side_effect=_fail_post_commit_parse):
                with self.assertRaises(ExportError):
                    F5TTSExporter(transcripts_path=tx2, clean_target=True).export(manifest_path, good_out)

            self.assertGreaterEqual(parse_calls[0], 2)
            with open(final_csv, "rb") as f:
                self.assertEqual(f.read(), orig_csv)
            with open(final_rcpt, "rb") as f:
                self.assertEqual(f.read(), orig_rcpt)
            self.assertEqual(
                {fn: compute_file_sha256(os.path.join(final_wavs, fn)) for fn in sorted(os.listdir(final_wavs))},
                orig_wav_hashes,
            )
            self.assertEqual([e for e in os.listdir(good_out) if e.startswith(".prismclean_")], [])

    def test_p1_04_independent_review_stores_serialize_without_lost_updates(self):
        """P1-04: Two independent ReviewOverrideStore instances racing at expected_revision=0 cannot both succeed."""
        with tempfile.TemporaryDirectory() as td:
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            ids = [r["id"] for r in manifest.records]

            store_a = ReviewOverrideStore(manifest)
            store_b = ReviewOverrideStore(manifest)
            barrier = threading.Barrier(2)
            accepted = []
            conflicts = []

            def _race(store, rid):
                barrier.wait()
                try:
                    st = store.update(rid, "quarantine", expected_revision=0)
                    accepted.append((rid, st["revision"]))
                except ReviewConflictError:
                    conflicts.append(rid)

            t1 = threading.Thread(target=_race, args=(store_a, ids[0]))
            t2 = threading.Thread(target=_race, args=(store_b, ids[1]))
            t1.start(); t2.start(); t1.join(); t2.join()

            self.assertEqual(len(accepted), 1, f"Expected exactly 1 winner, got {accepted}")
            self.assertEqual(len(conflicts), 1, f"Expected 1 ReviewConflictError, got {conflicts}")

            # Independent non-conflicting updates across two stores preserve BOTH decisions
            store_a.update(ids[2], "quarantine")
            store_b.update(ids[3], "quarantine")
            final_state = store_a.load()
            self.assertIn(ids[2], final_state["overrides"])
            self.assertIn(ids[3], final_state["overrides"])
            self.assertEqual(final_state["revision"], 3)

    def test_p1_05_p1_06_f5_transcript_strict_csv_and_recommended_command(self):
        """P1-05 & P1-06: Reject unquoted extra pipe & quoted embedded newline; recommended_command passes metadata.csv."""
        with tempfile.TemporaryDirectory() as td:
            # P1-05a: Unquoted extra pipe must be rejected (NOT silently truncated!)
            extra_pipe = os.path.join(td, "extra_pipe.csv")
            with open(extra_pipe, "w", encoding="utf-8") as f:
                f.write("a|Hello there|my friend\n")
            with self.assertRaises(TranscriptValidationError):
                load_transcript_mapping(extra_pipe)

            # P1-05b: Quoted embedded newline must be rejected (NOT merged by splitlines!)
            embedded_nl = os.path.join(td, "embedded_nl.csv")
            with open(embedded_nl, "w", encoding="utf-8", newline="") as f:
                f.write('a|"hello\nworld"\n')
            with self.assertRaises(TranscriptValidationError):
                load_transcript_mapping(embedded_nl)

            # Valid quoted pipe parses cleanly without data loss
            quoted_pipe = os.path.join(td, "quoted_pipe.csv")
            with open(quoted_pipe, "w", encoding="utf-8", newline="") as f:
                f.write('a|"Hello | friend"\n')
            parsed = load_transcript_mapping(quoted_pipe)
            self.assertEqual(parsed, {"a": "Hello | friend"})

            # P1-06: Export receipt recommended_command must pass metadata.csv, not parent dir
            _, _, manifest_path = _create_sample_run(td, sr=44100, include_antiphase=False, n_clean=4)
            manifest = load_and_validate_manifest(manifest_path)
            tx_path = os.path.join(td, "tx.json")
            with open(tx_path, "w", encoding="utf-8") as f:
                json.dump({r["id"]: f"Distinct sentence {i}." for i, r in enumerate(manifest.records)}, f)
            f5_out = os.path.join(td, "f5_cmd_check")
            rcpt = F5TTSExporter(transcripts_path=tx_path).export(manifest_path, f5_out)
            self.assertIn(rcpt["metadata_csv"], rcpt["recommended_command"])
            self.assertTrue(rcpt["metadata_csv"].endswith("metadata.csv"))


if __name__ == "__main__":
    unittest.main()
