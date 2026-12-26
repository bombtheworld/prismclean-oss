"""Unit tests for PrismClean OSS core model, audio quality gate, and reversible trimming."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unicodedata
import unittest
from unittest import mock
import wave
from contextlib import redirect_stderr
import numpy as np

from prismclean.adapters.audio import (
    AudioVocalAdapter,
    _decode_to_stereo_float,
    _read_wav_pcm_stereo,
    _stft_center_isolate_and_hpf,
    trim_vocal_head_tail,
)
from prismclean.cli import main as cli_main
from prismclean.core.model import PrismCleanNet
from prismclean.core.pipeline import PrismCleanPipeline
from prismclean.report import write_html_report


def _write_wav(path: str, samples: np.ndarray, sr: int = 44100) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    nch = 1 if samples.ndim == 1 else samples.shape[1]
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class TestPrismCleanCore(unittest.TestCase):
    def test_prismcleannet_outlier_detection_and_roundtrip(self):
        rng = np.random.default_rng(7)
        t = rng.normal(0, 1, size=(80, 2))
        W = rng.normal(0, 1, size=(2, 6))
        clean = t @ W + rng.normal(0, 0.08, size=(80, 6))
        outliers = rng.uniform(5.0, 9.0, size=(8, 6))
        X = np.vstack([clean, outliers])
        names = [f"dim_{i}" for i in range(6)]

        model = PrismCleanNet(epochs=180, seed=7)
        model.fit(X, feature_names=names)
        out = model.score(X)

        self.assertGreater(float(np.mean(out.quality_scores[:80])), float(np.mean(out.quality_scores[80:])) + 25.0)
        self.assertLess(model.train_history_[-1], model.train_history_[0])

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "weights.npz")
            model.save(p)
            loaded = PrismCleanNet.load(p)
            out2 = loaded.score(X)
            np.testing.assert_allclose(out.quality_scores, out2.quality_scores, atol=1e-6)

    def test_non_destructive_head_tail_trim_with_safety_collar(self):
        sr = 44100
        dur = 4.0
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sig = np.zeros(n, dtype=np.float32)

        # 0.0-0.8s quiet breath noise, 0.8-3.2s clean tonal singing, 3.2-4.0s quiet breath noise
        rng = np.random.default_rng(42)
        sig[: int(0.8 * sr)] = 0.002 * rng.normal(0, 1, int(0.8 * sr))
        active = (t >= 0.8) & (t <= 3.2)
        sig[active] = 0.25 * (
            0.7 * np.sin(2 * np.pi * 330.0 * t[active])
            + 0.3 * np.sin(2 * np.pi * 660.0 * t[active])
        )
        sig[int(3.2 * sr) :] = 0.002 * rng.normal(0, 1, n - int(3.2 * sr))

        trimmed, info = trim_vocal_head_tail(sig, sr, trim_pad_sec=0.06)
        self.assertTrue(info["trimmed"])
        # Safety collar preserves ~60ms before 0.8s and after 3.2s
        self.assertGreater(info["trim_head_sec"], 0.65)
        self.assertLess(info["trim_head_sec"], 0.78)
        self.assertGreater(info["trim_tail_sec"], 0.65)
        self.assertLess(info["trim_tail_sec"], 0.78)
        self.assertAlmostEqual(len(trimmed) / sr, dur - info["trim_head_sec"] - info["trim_tail_sec"], delta=0.02)

    def test_end_to_end_pipeline_manifest_and_quarantine(self):
        sr = 44100
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)

            # Create 5 clean tonal phrases + 1 severely clipped phrase
            for idx in range(5):
                dur = 3.2
                t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
                y = 0.22 * (
                    0.75 * np.sin(2 * np.pi * (340.0 + idx * 15.0) * t)
                    + 0.25 * np.sin(2 * np.pi * (680.0 + idx * 30.0) * t)
                )
                _write_wav(os.path.join(raw_dir, f"clean_{idx}.wav"), y.astype(np.float32), sr)

            # Clipped file (hard 0 dBFS flat-top clipping)
            dur = 3.2
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            bad = np.clip(2.5 * np.sin(2 * np.pi * 400.0 * t), -1.0, 1.0)
            _write_wav(os.path.join(raw_dir, "bad_clipped.wav"), bad.astype(np.float32), sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=100, seed=42))
            summary = pipeline.run(raw_dir, out_dir)
            report_path = write_html_report(summary, os.path.join(out_dir, "report.html"))

            self.assertEqual(summary.total_records, 6)
            self.assertGreaterEqual(summary.quarantine_count, 1)
            self.assertTrue(os.path.isfile(report_path))

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)

            self.assertIn("adapter_config", manifest)
            self.assertIn("hard_guardrails", manifest["adapter_config"])
            self.assertIn("limitations", manifest["adapter_config"])

            bad_recs = [r for r in manifest["records"] if r["source"] == "bad_clipped.wav"]
            self.assertEqual(len(bad_recs), 1)
            self.assertEqual(bad_recs[0]["status"], "quarantine")

            # Verify every record preserves exact integer sample + readable boundary metadata
            for rec in manifest["records"]:
                meta = rec["metadata"]
                for key in (
                    "source_path",
                    "sample_rate",
                    "raw_start_samp",
                    "raw_end_samp",
                    "trim_head_samp",
                    "trim_tail_samp",
                    "trimmed_start_samp",
                    "trimmed_end_samp",
                    "raw_start_sec",
                    "raw_end_sec",
                    "trimmed_start_sec",
                    "trimmed_end_sec",
                    "trim_pad_sec",
                ):
                    self.assertIn(key, meta)

    def test_adversarial_weak_consonant_onset_tail_and_sample_exact_rollback(self):
        """Adversarial Test 1: 50ms weak consonant onset & tail must survive both VAD and trimming."""
        sr = 44100
        dur = 4.6
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sig = np.zeros(n, dtype=np.float32)

        onset_s = int(1.00 * sr)   # 44100
        vowel_s = int(1.05 * sr)   # 46305 (50ms weak consonant onset)
        vowel_e = int(3.55 * sr)   # 156555 (2.50s strong vowel)
        tail_e = int(3.60 * sr)    # 158760 (50ms weak consonant tail)

        # Weak consonant onset & tail (-45 dBFS, well below VAD & frame RMS threshold)
        sig[onset_s:vowel_s] = (0.008 * np.sin(2 * np.pi * 2400.0 * t[onset_s:vowel_s])).astype(np.float32)
        sig[vowel_s:vowel_e] = (
            0.25 * (
                0.75 * np.sin(2 * np.pi * 330.0 * t[vowel_s:vowel_e])
                + 0.25 * np.sin(2 * np.pi * 660.0 * t[vowel_s:vowel_e])
            )
        ).astype(np.float32)
        sig[vowel_e:tail_e] = (0.008 * np.sin(2 * np.pi * 2600.0 * t[vowel_e:tail_e])).astype(np.float32)

        adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0, trim_pad_sec=0.06)
        stereo = np.stack([sig, sig], axis=1)
        spans = adapter._slice_active_segments(stereo, sr)
        self.assertEqual(len(spans), 1)
        raw_s, raw_e = spans[0]
        self.assertLessEqual(raw_s, onset_s, f"VAD chopped weak onset: raw_s={raw_s} > onset_s={onset_s}")
        self.assertGreaterEqual(raw_e, tail_e, f"VAD chopped weak tail: raw_e={raw_e} < tail_e={tail_e}")

        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)
            _write_wav(os.path.join(raw_dir, "consonant_target.wav"), sig, sr)

            for idx in range(4):
                t_c = np.linspace(0.0, 3.0, int(sr * 3.0), endpoint=False)
                y_c = 0.24 * (
                    0.75 * np.sin(2 * np.pi * (320.0 + idx * 15.0) * t_c)
                    + 0.25 * np.sin(2 * np.pi * (640.0 + idx * 30.0) * t_c)
                )
                _write_wav(os.path.join(raw_dir, f"ref_{idx}.wav"), y_c.astype(np.float32), sr)

            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=80, seed=42))
            pipeline.run(raw_dir, out_dir)

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)

            target_recs = [r for r in manifest["records"] if r["source"] == "consonant_target.wav"]
            self.assertEqual(len(target_recs), 1)
            rec = target_recs[0]
            self.assertEqual(rec["status"], "repaired")
            meta = rec["metadata"]

            # Zero lost consonant samples at both onset and tail
            self.assertLessEqual(meta["raw_start_samp"], onset_s)
            self.assertGreaterEqual(meta["raw_end_samp"], tail_e)
            self.assertLessEqual(meta["trimmed_start_samp"], onset_s)
            self.assertGreaterEqual(meta["trimmed_end_samp"], tail_e)

            # Exact integer sample rollback invariants
            self.assertEqual(meta["trimmed_start_samp"], meta["raw_start_samp"] + meta["trim_head_samp"])
            self.assertEqual(meta["trimmed_end_samp"], meta["raw_end_samp"] - meta["trim_tail_samp"])
            out_stereo, out_sr = _read_wav_pcm_stereo(rec["output_path"])
            self.assertEqual(out_sr, sr)
            self.assertEqual(len(out_stereo), meta["trimmed_end_samp"] - meta["trimmed_start_samp"])

    def test_adversarial_silence_breath_noise_and_phase_inverted_stereo(self):
        """Adversarial Test 2: Pure silence, broadband breath noise, and R = -L stereo must never crash or pass as clean."""
        sr = 44100
        dur = 3.2
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        rng = np.random.default_rng(2026)

        zeros = np.zeros(n, dtype=np.float32)
        breath = (0.08 * rng.normal(0.0, 1.0, size=n)).astype(np.float32)
        tone = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        phase_inv = np.stack([tone, -tone], axis=1)

        # Direct DSP safety checks (finite outputs, zero NaN/Inf)
        iso_inv = _stft_center_isolate_and_hpf(phase_inv, sr)
        self.assertTrue(np.all(np.isfinite(iso_inv)))
        trimmed_zero, zero_meta = trim_vocal_head_tail(zeros, sr)
        self.assertFalse(zero_meta["trimmed"])
        self.assertTrue(np.all(np.isfinite(trimmed_zero)))

        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)

            for idx in range(5):
                y = 0.22 * (
                    0.75 * np.sin(2 * np.pi * (330.0 + idx * 20.0) * t)
                    + 0.25 * np.sin(2 * np.pi * (660.0 + idx * 40.0) * t)
                )
                _write_wav(os.path.join(raw_dir, f"clean_{idx}.wav"), y.astype(np.float32), sr)

            silence_path = os.path.join(raw_dir, "pure_silence.wav")
            _write_wav(silence_path, zeros, sr)
            _write_wav(os.path.join(raw_dir, "pure_breath.wav"), breath, sr)
            _write_wav(os.path.join(raw_dir, "phase_inverted.wav"), phase_inv, sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            self.assertEqual(adapter.extract(silence_path), [])

            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=80, seed=42))
            summary = pipeline.run(raw_dir, out_dir)

            # All numeric features & scores must be strictly finite
            for d in summary.decisions:
                self.assertTrue(np.isfinite(d.quality_score))
                self.assertTrue(np.isfinite(d.anomaly_score))
                for val in d.record.features.values():
                    self.assertTrue(np.isfinite(val))

            by_src = {d.record.source: d for d in summary.decisions}
            self.assertNotIn("pure_silence.wav", by_src)
            self.assertEqual(by_src["pure_breath.wav"].status, "quarantine")
            self.assertEqual(by_src["phase_inverted.wav"].status, "quarantine")
            self.assertAlmostEqual(by_src["phase_inverted.wav"].record.features["lr_corr"], -1.0, places=4)
            self.assertLessEqual(by_src["phase_inverted.wav"].record.features["side_mid_ratio"], 100.0)
            for idx in range(5):
                self.assertEqual(by_src[f"clean_{idx}.wav"].status, "repaired")

    def test_adversarial_mono_vs_duplicated_stereo_consistency(self):
        """Adversarial Test 3: Mono WAV and duplicated stereo WAV (L == R) must produce identical STFT & features."""
        sr = 44100
        dur = 3.2
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        mono_sig = (
            0.22 * (
                0.7 * np.sin(2 * np.pi * 350.0 * t)
                + 0.3 * np.sin(2 * np.pi * 700.0 * t)
            )
        ).astype(np.float32)
        stereo_dup = np.stack([mono_sig, mono_sig], axis=1)

        with tempfile.TemporaryDirectory() as td:
            mono_path = os.path.join(td, "mono.wav")
            stereo_path = os.path.join(td, "stereo.wav")
            _write_wav(mono_path, mono_sig, sr)
            _write_wav(stereo_path, stereo_dup, sr)

            dec_mono, sr1 = _decode_to_stereo_float(mono_path, target_sr=sr)
            dec_stereo, sr2 = _decode_to_stereo_float(stereo_path, target_sr=sr)
            self.assertEqual(sr1, sr2)
            np.testing.assert_allclose(dec_mono, dec_stereo, atol=1e-6)

            iso_mono = _stft_center_isolate_and_hpf(dec_mono, sr)
            iso_stereo = _stft_center_isolate_and_hpf(dec_stereo, sr)
            np.testing.assert_allclose(iso_mono, iso_stereo, atol=1e-6)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            rec_mono = adapter.extract(mono_path)
            rec_stereo = adapter.extract(stereo_path)
            self.assertEqual(len(rec_mono), 1)
            self.assertEqual(len(rec_stereo), 1)
            self.assertEqual(rec_mono[0].metadata["raw_start_samp"], rec_stereo[0].metadata["raw_start_samp"])
            self.assertEqual(rec_mono[0].metadata["raw_end_samp"], rec_stereo[0].metadata["raw_end_samp"])
            for k in rec_mono[0].features:
                self.assertAlmostEqual(rec_mono[0].features[k], rec_stereo[0].features[k], places=6)

    def test_adversarial_validation_and_same_stem_collision_guard(self):
        """Adversarial Test 4: Invalid bounds must fail fast (no infinite loop/IndexError) and same-stem files must not overwrite."""
        with self.assertRaises(ValueError):
            PrismCleanNet(epochs=0)
        with self.assertRaises(ValueError):
            PrismCleanNet(epochs=-3)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(max_slice_sec=0.0)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(min_slice_sec=0.0)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(min_slice_sec=5.0, max_slice_sec=2.0)
        with self.assertRaises(ValueError):
            AudioVocalAdapter(trim_pad_sec=-0.05)

        for bad_argv in (
            ["clean", "in_dir", "--out", "out_dir", "--epochs", "0"],
            ["clean", "in_dir", "--out", "out_dir", "--max-slice", "0"],
            ["clean", "in_dir", "--out", "out_dir", "--min-slice", "5", "--max-slice", "2"],
        ):
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

        # Same-stem different-extension (clip.wav + clip.mp3) and space-vs-underscore collision
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)

            f_wav = os.path.join(raw_dir, "clip.wav")
            f_mp3 = os.path.join(raw_dir, "clip.mp3")
            f_space = os.path.join(raw_dir, "my clip.wav")
            f_under = os.path.join(raw_dir, "my_clip.wav")

            sig_wav = (0.22 * np.sin(2 * np.pi * 340.0 * t)).astype(np.float32)
            sig_mp3 = (0.22 * np.sin(2 * np.pi * 480.0 * t)).astype(np.float32)
            sig_space = (0.22 * np.sin(2 * np.pi * 390.0 * t)).astype(np.float32)
            sig_under = (0.22 * np.sin(2 * np.pi * 430.0 * t)).astype(np.float32)

            _write_wav(f_wav, sig_wav, sr)
            with open(f_mp3, "wb") as fp:
                fp.write(b"fake-mp3-placeholder")
            _write_wav(f_space, sig_space, sr)
            _write_wav(f_under, sig_under, sr)

            real_decode = _decode_to_stereo_float

            def _mock_decode(path: str, target_sr: int = 44100):
                if path.endswith(".mp3"):
                    return np.stack([sig_mp3, sig_mp3], axis=1), target_sr
                return real_decode(path, target_sr=target_sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            with mock.patch("prismclean.adapters.audio._decode_to_stereo_float", side_effect=_mock_decode):
                pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=60, seed=42))
                summary = pipeline.run(raw_dir, out_dir)

            self.assertEqual(summary.total_records, 4)
            record_ids = [d.record.record_id for d in summary.decisions]
            output_paths = [d.output_path for d in summary.decisions]
            self.assertEqual(len(set(record_ids)), 4, f"Duplicate record_ids found: {record_ids}")
            self.assertEqual(len(set(output_paths)), 4, f"Overwritten output paths: {output_paths}")
            for p in output_paths:
                self.assertIsNotNone(p)
                self.assertTrue(os.path.isfile(p))

            # Verify clip.wav and clip.mp3 produced distinct non-overwritten audio contents
            by_src = {d.record.source: d.output_path for d in summary.decisions}
            w1, _ = _read_wav_pcm_stereo(by_src["clip.wav"])
            w2, _ = _read_wav_pcm_stereo(by_src["clip.mp3"])
            self.assertFalse(np.allclose(w1[:2000], w2[:2000], atol=1e-2))

    def test_regression_refuse_overwrite_when_input_is_output_cleaned_dir(self):
        """Regression (Codex P0-1): input_dir == out/cleaned with a.wav & a_slice_001.wav must refuse without overwriting."""
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "out")
            cleaned_in = os.path.join(out_dir, "cleaned")
            os.makedirs(cleaned_in)

            files_and_freqs = [
                ("a.wav", 330.0),
                ("a_slice_001.wav", 440.0),
                ("b.wav", 360.0),
                ("c.wav", 390.0),
            ]
            orig_bytes = {}
            for name, freq in files_and_freqs:
                p = os.path.join(cleaned_in, name)
                sig = (0.22 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                _write_wav(p, sig, sr)
                with open(p, "rb") as fp:
                    orig_bytes[p] = fp.read()

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=40, seed=42))
            with self.assertRaises(ValueError):
                pipeline.run(cleaned_in, out_dir)

            # Verify zero source bytes were modified
            for p, expected in orig_bytes.items():
                with open(p, "rb") as fp:
                    self.assertEqual(fp.read(), expected)

    def test_regression_triple_prefix_collision_guard(self):
        """Regression (Codex P0-2): a b.wav, a_b.wav, and a_b_wav__2.wav must all produce unique export paths."""
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)

            for name, freq in (
                ("a b.wav", 330.0),
                ("a_b.wav", 370.0),
                ("a_b_wav__2.wav", 410.0),
                ("other.wav", 450.0),
            ):
                sig = (0.22 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                _write_wav(os.path.join(raw_dir, name), sig, sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=50, seed=42))
            summary = pipeline.run(raw_dir, out_dir)

            self.assertEqual(summary.total_records, 4)
            ids = [d.record.record_id for d in summary.decisions]
            paths = [d.output_path for d in summary.decisions]
            self.assertEqual(len(set(ids)), 4, f"Duplicate record_ids: {ids}")
            self.assertEqual(len(set(paths)), 4, f"Duplicate output_paths: {paths}")
            for p in paths:
                self.assertTrue(os.path.isfile(p))

    def test_regression_hybrid_normal_plus_phase_inverted_and_audible_quarantine(self):
        """Regression (Codex P1-3 & P1-4): hybrid normal+anti-phase extracts both, and quarantine WAV stays audible stereo."""
        sr = 44100
        n3 = int(sr * 3.0)
        n1 = int(sr * 1.0)
        t3 = np.linspace(0.0, 3.0, n3, endpoint=False)
        normal_mono = (0.24 * (0.75 * np.sin(2 * np.pi * 350.0 * t3) + 0.25 * np.sin(2 * np.pi * 700.0 * t3))).astype(np.float32)
        normal_st = np.stack([normal_mono, normal_mono], axis=1)
        silence_st = np.zeros((n1, 2), dtype=np.float32)
        inv_tone = (0.25 * np.sin(2 * np.pi * 440.0 * t3)).astype(np.float32)
        inv_st = np.stack([inv_tone, -inv_tone], axis=1)
        hybrid = np.vstack([normal_st, silence_st, inv_st])

        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)
            _write_wav(os.path.join(raw_dir, "hybrid.wav"), hybrid, sr)
            for idx, amp in enumerate((0.20, 0.22, 0.25, 0.27)):
                y = (amp * (0.75 * np.sin(2 * np.pi * (330.0 + idx * 15.0) * t3) + 0.25 * np.sin(2 * np.pi * (660.0 + idx * 30.0) * t3))).astype(np.float32)
                _write_wav(os.path.join(raw_dir, f"ref_{idx}.wav"), y, sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=60, seed=42))
            summary = pipeline.run(raw_dir, out_dir)

            hybrid_decs = sorted(
                [d for d in summary.decisions if d.record.source == "hybrid.wav"],
                key=lambda d: d.record.metadata["raw_start_samp"],
            )
            self.assertEqual(len(hybrid_decs), 2, "Both normal and phase-inverted segments must be extracted")
            self.assertEqual(hybrid_decs[0].status, "repaired")
            self.assertEqual(hybrid_decs[1].status, "quarantine")

            # Quarantined phase-inverted WAV must remain audible stereo (peak > 0.2, not silent 0.0)
            q_stereo, q_sr = _read_wav_pcm_stereo(hybrid_decs[1].output_path)
            self.assertEqual(q_sr, sr)
            self.assertGreater(float(np.max(np.abs(q_stereo))), 0.20)
            self.assertLess(float(np.corrcoef(q_stereo[:, 0], q_stereo[:, 1])[0, 1]), -0.95)

    def test_regression_max_slice_upper_bound_strictly_respected_with_padding(self):
        """Regression (Codex P1-5): 8.5s active audio flanked by silence must never export > max_slice_sec (8.5s)."""
        sr = 44100
        dur = 10.5
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sig = np.zeros(n, dtype=np.float32)
        s0, s1 = int(1.0 * sr), int(9.5 * sr)
        sig[s0:s1] = (
            0.22 * (
                0.75 * np.sin(2 * np.pi * 340.0 * t[s0:s1])
                + 0.25 * np.sin(2 * np.pi * 680.0 * t[s0:s1])
            )
        ).astype(np.float32)
        stereo = np.stack([sig, sig], axis=1)

        # Case A: default min=2.5, max=8.5 (splittable)
        adapter_default = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.5, max_slice_sec=8.5, trim_pad_sec=0.06)
        spans_a = adapter_default._slice_active_segments(stereo, sr)
        self.assertGreaterEqual(len(spans_a), 1)
        max_samp = int(round(8.5 * sr))
        for a, b in spans_a:
            self.assertLessEqual(b - a, max_samp, f"Slice exceeded max_slice_sec: {(b - a) / sr:.4f}s > 8.5s")

        # Case B: unsplittable min=5.0, max=8.5 (padding excess trimmed symmetrically to <= 8.5s)
        adapter_wide = AudioVocalAdapter(target_sr=sr, min_slice_sec=5.0, max_slice_sec=8.5, trim_pad_sec=0.06)
        spans_b = adapter_wide._slice_active_segments(stereo, sr)
        self.assertEqual(len(spans_b), 1)
        self.assertLessEqual(spans_b[0][1] - spans_b[0][0], max_samp)

    def test_regression_non_finite_cli_and_api_arguments(self):
        """Regression (Codex CLI bug): nan/inf float flags must exit with CLI code 2 and raise ValueError in API."""
        with self.assertRaises(ValueError):
            AudioVocalAdapter(trim_pad_sec=float("nan"))
        with self.assertRaises(ValueError):
            AudioVocalAdapter(max_slice_sec=float("inf"))
        with self.assertRaises(ValueError):
            PrismCleanNet(lr=float("nan"))
        with self.assertRaises(ValueError):
            PrismCleanPipeline(adapter=AudioVocalAdapter(), min_quality=float("nan"))

        for bad_argv in (
            ["clean", "in_dir", "--out", "out_dir", "--trim-pad", "nan"],
            ["clean", "in_dir", "--out", "out_dir", "--max-slice", "inf"],
            ["clean", "in_dir", "--out", "out_dir", "--rms", "-inf"],
            ["clean", "in_dir", "--out", "out_dir", "--seed", "-1"],
        ):
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)

        # Invalid seed types/values must fail fast in __init__ with ValueError
        for bad_seed in (float("inf"), float("nan"), -1, True, "42"):
            with self.assertRaises(ValueError):
                PrismCleanNet(seed=bad_seed)  # type: ignore[arg-type]

    def test_regression_hardlink_same_inode_refuses_overwrite(self):
        """Regression (Codex Round-3 P0): hardlinked output target sharing source inode must refuse without modifying source."""
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            cleaned_dir = os.path.join(out_dir, "cleaned")
            os.makedirs(raw_dir)
            os.makedirs(cleaned_dir)

            src_a = os.path.join(raw_dir, "a.wav")
            for name, freq, amp in (
                ("a.wav", 330.0, 0.21),
                ("b.wav", 360.0, 0.23),
                ("c.wav", 390.0, 0.25),
                ("d.wav", 420.0, 0.27),
            ):
                sig = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                _write_wav(os.path.join(raw_dir, name), sig, sr)

            with open(src_a, "rb") as fp:
                orig_a = fp.read()

            # Pre-populate output target as a hardlink to source a.wav
            hardlink_target = os.path.join(cleaned_dir, "a_slice_001.wav")
            os.link(src_a, hardlink_target)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=40, seed=42))
            with self.assertRaises(ValueError):
                pipeline.run(raw_dir, out_dir)

            with open(src_a, "rb") as fp:
                self.assertEqual(fp.read(), orig_a)

    def test_regression_case_and_unicode_nfd_filename_collision_guard(self):
        """Regression (Codex Round-3/4 P1): a b.wav vs A_b.wav and É b.wav vs e\\u0301_b.wav must not collide on macOS."""
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        with tempfile.TemporaryDirectory() as td:
            raw_dir = os.path.join(td, "raw")
            out_dir = os.path.join(td, "out")
            os.makedirs(raw_dir)

            for name, freq, amp in (
                ("a b.wav", 330.0, 0.21),
                ("A_b.wav", 410.0, 0.23),
                ("\u00c9 b.wav", 350.0, 0.24),
                ("e\u0301_b.wav", 450.0, 0.26),
            ):
                sig = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                _write_wav(os.path.join(raw_dir, name), sig, sr)

            adapter = AudioVocalAdapter(target_sr=sr, min_slice_sec=2.0, max_slice_sec=6.0)
            pipeline = PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=50, seed=42))
            summary = pipeline.run(raw_dir, out_dir)

            self.assertEqual(summary.total_records, 4)
            norm_keys = [
                unicodedata.normalize("NFD", os.path.realpath(d.output_path).casefold())
                for d in summary.decisions
                if d.output_path
            ]
            self.assertEqual(len(set(norm_keys)), 4, f"NFD+casefold collision in output paths: {norm_keys}")

            # Verify all 4 output files exist on disk with distinct inodes & distinct audio contents
            inodes = {
                (os.stat(d.output_path).st_dev, os.stat(d.output_path).st_ino)
                for d in summary.decisions
                if d.output_path
            }
            self.assertEqual(len(inodes), 4)
            by_norm_src = {
                unicodedata.normalize("NFC", d.record.source): d.output_path
                for d in summary.decisions
            }
            w1, _ = _read_wav_pcm_stereo(by_norm_src["a b.wav"])
            w2, _ = _read_wav_pcm_stereo(by_norm_src["A_b.wav"])
            w3, _ = _read_wav_pcm_stereo(by_norm_src["\u00c9 b.wav"])
            w4, _ = _read_wav_pcm_stereo(by_norm_src["\u00e9_b.wav"])
            self.assertFalse(np.allclose(w1[:2000], w2[:2000], atol=1e-2))
            self.assertFalse(np.allclose(w3[:2000], w4[:2000], atol=1e-2))

    def test_v1_1_bandlimited_broadband_hiss_caught_without_flagging_sibilant_speech(self):
        """v1.1 regression: band-limited 350-5500 Hz broadband hiss must be flagged by core DSP while clean sibilant speech passes."""
        sr = 24000
        n = sr * 3
        rng = np.random.default_rng(2026)
        ad = AudioVocalAdapter(target_sr=sr)

        # 1. Band-limited broadband hiss (350-5500 Hz) that previously bypassed whole-slice FFT flatness
        raw = rng.normal(0.0, 1.0, size=n)
        spec = np.fft.rfft(raw)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        spec[(freqs < 350.0) | (freqs > 5500.0)] = 0.0
        hiss = np.fft.irfft(spec, n=n)
        hiss = (hiss / (np.sqrt(np.mean(hiss ** 2)) + 1e-9) * 0.12).astype(np.float32)
        feats_hiss, flags_hiss = ad._compute_slice_features(np.stack([hiss, hiss], axis=1), sr)
        self.assertGreater(feats_hiss["spectral_flatness"], ad.max_spectral_flatness)
        self.assertTrue(any("宽带气声/底噪过高" in f for f in flags_hiss), f"Expected flatness flag, got {flags_hiss}")

        # 2. Clean gliding harmonic speech with 25% unvoiced /s/ bursts must stay well below threshold
        t = np.linspace(0.0, 3.0, n, endpoint=False)
        f0 = 260.0 + 40.0 * np.sin(2.0 * np.pi * 1.1 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / sr
        speech = sum((1.0 / (h ** 0.8)) * np.sin(h * phase) for h in range(2, 12))
        speech = (speech / (np.sqrt(np.mean(speech ** 2)) + 1e-9) * 0.14).astype(np.float32)
        speech[: int(0.4 * sr)] = rng.normal(0.0, 0.05, size=int(0.4 * sr)).astype(np.float32)
        speech[int(1.5 * sr) : int(1.85 * sr)] = rng.normal(0.0, 0.05, size=int(0.35 * sr)).astype(np.float32)
        feats_sp, flags_sp = ad._compute_slice_features(np.stack([speech, speech], axis=1), sr)
        self.assertLess(feats_sp["spectral_flatness"], 0.10)
        self.assertEqual(flags_sp, [], f"Clean sibilant speech unexpectedly flagged: {flags_sp}")


if __name__ == "__main__":
    unittest.main()
