"""Local unit & adversarial regression tests for the Phase 3 ablation benchmark harness."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import wave
import numpy as np

_BENCH_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmarks", "phase3_ablation")
)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import prepare_benchmark  # noqa: E402
import eval_tier1  # noqa: E402
import eval_tier2_gpu  # noqa: E402
import verify_upstream_loaders  # noqa: E402

from prismclean.adapters.audio import AudioVocalAdapter  # noqa: E402
from prismclean.core.model import PrismCleanNet  # noqa: E402
from prismclean.core.pipeline import PrismCleanPipeline  # noqa: E402


def _write_wav(path: str, samples: np.ndarray, sr: int = 24000) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    nch = 1 if samples.ndim == 1 else samples.shape[1]
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _synth_voice(
    dur: float,
    sr: int,
    *,
    f0: float,
    formants: tuple[tuple[float, float], ...],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False)
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 20):
        freq = h * f0
        if freq >= 0.45 * sr:
            break
        gain = sum(fw * np.exp(-0.5 * ((freq - fc) / (0.22 * fc)) ** 2) for fc, fw in formants)
        if gain > 0.02:
            sig += gain * np.sin(2.0 * np.pi * freq * t + float(rng.uniform(0, 2 * np.pi)))
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-9
    return (sig / rms * 0.20).astype(np.float32)


def _create_mini_libritts_r(root: str, sr: int = 24000) -> str:
    """Create a synthetic LibriTTS-R tree where target speaker 1001 has truly separable chapters."""
    dev_clean = os.path.join(root, "dev-clean")
    # Target 1001: 24 utts in chap_01 (train) + 10 utts in chap_02 (held-out)
    target_chapters = [("chap_01", 24), ("chap_02", 10)]
    for chap, cnt in target_chapters:
        for i in range(cnt):
            utt_id = f"1001_{chap}_{i:04d}"
            wav_p = os.path.join(dev_clean, "1001", chap, f"{utt_id}.wav")
            txt_p = os.path.join(dev_clean, "1001", chap, f"{utt_id}.normalized.txt")
            sig = _synth_voice(
                3.0, sr, f0=210.0 + (i % 4) * 5.0,
                formants=((650.0, 1.0), (1450.0, 0.7), (2600.0, 0.35)),
                seed=1001 + i + (100 if chap == "chap_02" else 0),
            )
            _write_wav(wav_p, sig, sr)
            with open(txt_p, "w", encoding="utf-8") as f:
                f.write(f"Target speaker chapter {chap} sentence number {i}.\n")

    # Impostors & eval sources
    others = [
        ("2001", 125.0, ((320.0, 1.0), (880.0, 0.5), (3900.0, 0.85)), 8),
        ("2002", 310.0, ((850.0, 1.0), (2100.0, 0.8), (3400.0, 0.5)), 8),
        ("3001", 180.0, ((500.0, 1.0), (1200.0, 0.7), (2500.0, 0.4)), 6),
        ("3002", 250.0, ((720.0, 1.0), (1700.0, 0.6), (2900.0, 0.4)), 6),
    ]
    for spk_id, base_f0, formants, count in others:
        for i in range(count):
            utt_id = f"{spk_id}_c1_{i:04d}"
            wav_p = os.path.join(dev_clean, spk_id, "c1", f"{utt_id}.wav")
            txt_p = os.path.join(dev_clean, spk_id, "c1", f"{utt_id}.normalized.txt")
            sig = _synth_voice(3.0, sr, f0=base_f0 + (i % 4) * 5.0, formants=formants, seed=int(spk_id) + i)
            _write_wav(wav_p, sig, sr)
            with open(txt_p, "w", encoding="utf-8") as f:
                f.write(f"Speaker {spk_id} sentence number {i}.\n")
    return dev_clean


class TestPhase3BenchmarkHarness(unittest.TestCase):
    def test_prepare_benchmark_chapter_disjoint_equal_pools_and_tier1_eval(self):
        with tempfile.TemporaryDirectory() as td:
            corpus = _create_mini_libritts_r(td, sr=24000)
            bench_dir = os.path.join(td, "bench")
            bench_dir2 = os.path.join(td, "bench2")

            m1 = prepare_benchmark.build_phase3_benchmark(
                corpus, bench_dir, seed=2026,
                train_target_count=20, eval_target_ref_count=5, eval_source_count=6,
            )
            m2 = prepare_benchmark.build_phase3_benchmark(
                corpus, bench_dir2, seed=2026,
                train_target_count=20, eval_target_ref_count=5, eval_source_count=6,
            )

            # Strict determinism
            self.assertEqual(
                [(x["filename"], x["category"], x["sha256"]) for x in m1["dirty_raw"]],
                [(x["filename"], x["category"], x["sha256"]) for x in m2["dirty_raw"]],
            )

            # P1-4: True strict chapter-disjoint split verified!
            self.assertTrue(m1["splits"]["chapter_disjoint"])
            train_chaps = set(m1["splits"]["target_train_chapters"])
            held_chaps = set(m1["splits"]["target_heldout_chapters"])
            self.assertTrue(train_chaps and held_chaps)
            self.assertTrue(train_chaps.isdisjoint(held_chaps))
            self.assertEqual({x["chapter_id"] for x in m1["oracle_full_clean"]}, train_chaps)
            heldout_actual_chaps = (
                {m1["speaker_ref"]["chapter_id"], m1["vc_prompt"]["chapter_id"]}
                | {x["chapter_id"] for x in m1["eval_target_refs"]}
            )
            self.assertEqual(heldout_actual_chaps, held_chaps)

            # P1-5: Unconfounded equal pool sizes (oracle_full_clean == dirty_raw == 20)
            self.assertTrue(m1["counts"]["equal_pool_size_verified"])
            self.assertEqual(m1["counts"]["oracle_full_clean"], 20)
            self.assertEqual(m1["counts"]["dirty_raw_total"], 20)
            self.assertEqual(
                m1["counts"]["oracle_perfect_gate"],
                m1["counts"]["dirty_raw_by_category"]["clean"]
                + m1["counts"]["dirty_raw_by_category"]["clean_dirty_edges"],
            )

            # Single-chapter speaker fails fast by default unless --allow-same-chapter-split
            with self.assertRaises(ValueError):
                prepare_benchmark.build_phase3_benchmark(
                    corpus, os.path.join(td, "bench_fail"),
                    target_speaker="2001", train_target_count=4, eval_target_ref_count=2, eval_source_count=4,
                )

            # Run real PrismClean (default thresholds + mfcc) and evaluate Tier 1
            run_dir = os.path.join(td, "pc_run")
            adapter = AudioVocalAdapter(
                target_sr=24000, min_slice_sec=1.5, max_slice_sec=12.0, speaker_backend="mfcc"
            )
            PrismCleanPipeline(adapter=adapter, model=PrismCleanNet(epochs=80, seed=42)).run(
                m1["directories"]["dirty_raw"], run_dir
            )

            bench_manifest_path = os.path.join(bench_dir, "benchmark_manifest.json")
            rep = eval_tier1.evaluate_tier1(bench_manifest_path, run_dir, arm_name="prismclean_mfcc")
            self.assertGreaterEqual(rep["metrics"]["acoustic_defect_recall"], 0.85)
            self.assertLessEqual(rep["metrics"]["clean_false_positive_rate"], 0.25)

            # P1-3: Full honest denominator accounting on clean_dirty_edges (no fabricated speech threshold!)
            ta = rep["trim_boundary_audit"]
            self.assertEqual(
                ta["retained_intact_single_slice"] + ta["retained_split_or_partial"] + ta["dropped_or_quarantined"],
                ta["total_clean_dirty_edges"],
            )
            self.assertGreater(ta["mean_injected_padding_removed_pct"], 50.0)
            self.assertLessEqual(ta["mean_head_orig_clip_encroachment_ms"], 15.0)
            self.assertLessEqual(ta["mean_tail_orig_clip_encroachment_ms"], 15.0)
            for item in m1["dirty_raw"]:
                if item["edge_bounds"]:
                    self.assertNotIn("orig_active_start_samp", item["edge_bounds"])

            md = eval_tier1.format_tier1_markdown([rep])
            self.assertIn("prismclean_mfcc", md)

    def test_codex_upstream_verification_guards_rvc_coverage_and_f5_partial_fragment(self):
        with tempfile.TemporaryDirectory() as td:
            # P1-7: RVC per-input coverage guard catches 1 failed input + 1 multi-chunk input!
            exp_dir = os.path.join(td, "rvc_exp")
            os.makedirs(os.path.join(exp_dir, "0_gt_wavs"))
            os.makedirs(os.path.join(exp_dir, "1_16k_wavs"))
            # 2 exported inputs expected (indices 0 and 1): index 0 failed, index 1 produced TWO chunks (1_0, 1_1)
            for fn in ("1_0.wav", "1_1.wav"):
                _write_wav(os.path.join(exp_dir, "0_gt_wavs", fn), np.ones(4000, dtype=np.float32) * 0.1, 40000)
                _write_wav(os.path.join(exp_dir, "1_16k_wavs", fn), np.ones(1600, dtype=np.float32) * 0.1, 16000)
            cov_bad = verify_upstream_loaders._check_rvc_per_input_coverage(exp_dir, expected_inputs=2)
            self.assertFalse(cov_bad["all_inputs_covered"])
            self.assertEqual(cov_bad["missing_gt_input_indices"], [0])

            # Add input 0 -> now full per-input coverage passes!
            _write_wav(os.path.join(exp_dir, "0_gt_wavs", "0_0.wav"), np.ones(4000, dtype=np.float32) * 0.1, 40000)
            _write_wav(os.path.join(exp_dir, "1_16k_wavs", "0_0.wav"), np.ones(1600, dtype=np.float32) * 0.1, 16000)
            cov_ok = verify_upstream_loaders._check_rvc_per_input_coverage(exp_dir, expected_inputs=2)
            self.assertTrue(cov_ok["all_inputs_covered"])

            # Codex RVC log-error parser regressions (token-level zero-counter stripping)
            self.assertEqual(
                verify_upstream_loaders._find_rvc_log_errors(
                    ["[Data slicing] Worker completed | Success: 9 | Failed: 0"]
                ),
                [],
            )
            self.assertTrue(verify_upstream_loaders._find_rvc_log_errors(["Failed: 1"]))
            self.assertTrue(verify_upstream_loaders._find_rvc_log_errors(["Failed: 10"]))
            self.assertTrue(
                verify_upstream_loaders._find_rvc_log_errors(["Failed: 0 | RuntimeError: decoder"])
            )
            self.assertTrue(
                verify_upstream_loaders._find_rvc_log_errors(["Traceback (most recent call last):"])
            )
            # Also verify subprocess extra_output_lines catch errors absent from preprocess.log
            cov_subproc_err = verify_upstream_loaders._check_rvc_per_input_coverage(
                exp_dir, expected_inputs=2, extra_output_lines=["Worker failed: 1"]
            )
            self.assertFalse(cov_subproc_err["all_inputs_covered"])

            # P1-8: F5 strict transcript mapper refuses a split sentence where 1 slice survived and 1 was quarantined!
            bench_p = os.path.join(td, "bench.json")
            with open(bench_p, "w", encoding="utf-8") as f:
                json.dump({"dirty_raw": [{"filename": "clip_000.wav", "transcript": "Full sentence text."}]}, f)
            run_dir = os.path.join(td, "run")
            os.makedirs(os.path.join(run_dir, "cleaned"))
            os.makedirs(os.path.join(run_dir, "quarantine"))
            _write_wav(os.path.join(run_dir, "cleaned", "clip_000_slice_001.wav"), np.ones(24000, dtype=np.float32) * 0.1, 24000)
            _write_wav(os.path.join(run_dir, "quarantine", "clip_000_slice_002.wav"), np.ones(24000, dtype=np.float32) * 0.1, 24000)
            with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "records": [
                            {
                                "id": "clip_000_slice_001",
                                "source": "clip_000.wav",
                                "status": "repaired",
                                "artifact_relpath": "cleaned/clip_000_slice_001.wav",
                                "metadata": {},
                            },
                            {
                                "id": "clip_000_slice_002",
                                "source": "clip_000.wav",
                                "status": "quarantine",
                                "artifact_relpath": "quarantine/clip_000_slice_002.wav",
                                "metadata": {},
                            },
                        ]
                    },
                    f,
                )
            tx_info = verify_upstream_loaders._build_strict_slice_transcripts(
                bench_p, run_dir, os.path.join(td, "tx.json")
            )
            self.assertEqual(tx_info["mapped_slices"], 0)
            self.assertEqual(tx_info["split_kept_sources"], ["clip_000.wav"])

    def test_tier2_pure_eval_math_and_demo_packaging(self):
        wer, cer = eval_tier2_gpu.compute_wer_cer("Hello, World!", "hello world")
        self.assertEqual(wer, 0.0)
        self.assertEqual(cer, 0.0)
        wer2, _ = eval_tier2_gpu.compute_wer_cer("the quick brown fox", "the quick red fox")
        self.assertAlmostEqual(wer2, 0.25, places=6)

        ci = eval_tier2_gpu.paired_bootstrap_ci([0.10, 0.12, 0.08, 0.11, 0.09])
        self.assertGreater(ci["ci95_low"], 0.07)
        self.assertLess(ci["ci95_high"], 0.13)

        dirty = {"u1": {"secs": 0.50}, "u2": {"secs": 0.50}, "u3": {"secs": 0.50}}
        clean = {"u1": {"secs": 0.52}, "u2": {"secs": 0.60}, "u3": {"secs": 0.95}}
        sel = eval_tier2_gpu.select_deterministic_demo_ids(dirty, clean)
        self.assertEqual(sel["median_delta_id"], "u2")
        self.assertEqual(sel["fixed_ids"], ["u1", "u2"])

        with tempfile.TemporaryDirectory() as td:
            w1 = os.path.join(td, "a.wav")
            w2 = os.path.join(td, "b.wav")
            _write_wav(w1, np.zeros(24000 * 4, dtype=np.float32), 24000)
            _write_wav(w2, np.zeros(24000 * 4, dtype=np.float32), 24000)
            out = os.path.join(td, "demo.wav")
            info = eval_tier2_gpu.package_demo_clip([w1, w2], out, max_sec=10.5)
            self.assertIsNotNone(info)
            self.assertAlmostEqual(info["duration_sec"], 8.35, delta=0.05)

            # Clamping oversized first utterance cleanly to <= max_sec
            w_long = os.path.join(td, "long.wav")
            _write_wav(w_long, np.ones(24000 * 15, dtype=np.float32) * 0.1, 24000)
            info_long = eval_tier2_gpu.package_demo_clip([w_long], os.path.join(td, "demo_long.wav"), max_sec=10.5)
            self.assertIsNotNone(info_long)
            self.assertLessEqual(info_long["duration_sec"], 10.5)

    def test_colab_notebook_uses_checked_subprocesses_zero_bang_commands(self):
        nb_path = os.path.join(_BENCH_DIR, "PrismClean_Phase3_Colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 9)
        for cell in code_cells:
            for ln in cell.get("source", []):
                # P0-2: ZERO unchecked IPython '!' shell escapes allowed in code cells
                self.assertFalse(ln.lstrip().startswith("!"), f"Unchecked '!' command in notebook: {ln!r}")
        all_src = "\n".join("".join(c.get("source", [])) for c in code_cells)
        self.assertIn("def run_checked(", all_src)
        self.assertIn("oracle_perfect_gate", all_src)
        self.assertIn("oracle_full_clean", all_src)
        self.assertIn("verify_upstream_loaders.py", all_src)
        self.assertIn("run_seedvc_batch_infer.py", all_src)
        self.assertIn("huggingface-hub==0.36.0", all_src)
        self.assertIn("phase3_smoke_preflight", all_src)
        self.assertIn("eval_tier2_gpu.py", all_src)


if __name__ == "__main__":
    unittest.main()
