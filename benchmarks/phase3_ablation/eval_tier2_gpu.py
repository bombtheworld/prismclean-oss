#!/usr/bin/env python3
"""
Phase 3 Tier 2 Independent Downstream Evaluation (Google Colab GPU).

Evaluates converted speech outputs across ablation arms using INDEPENDENT
pretrained evaluators (never PrismClean's own acoustic features or filter model):
  1. Speaker Similarity (SECS): SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb)
     cosine similarity against held-out disjoint target reference utterances.
  2. Intelligibility (WER / CER): OpenAI Whisper / faster-whisper ASR against
     ground-truth LibriTTS-R normalized transcripts.
  3. Signal Hygiene: output clipping rate and RMS consistency.
  4. Paired Bootstrap 95% Confidence Intervals (arm vs dirty_raw baseline) +
     deterministic, non-cherry-picked 10-second Before/After demo sample export.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


def normalize_english_text(text: str) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_wer_cer(ref_text: str, hyp_text: str) -> Tuple[float, float]:
    ref_norm = normalize_english_text(ref_text)
    hyp_norm = normalize_english_text(hyp_text)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _edit_distance(ref_words, hyp_words) / max(1, len(ref_words))
    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    cer = _edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars))
    return float(wer), float(cer)


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean_delta": round(float(np.mean(arr)), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
    }


def _read_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    """Read mono float32 audio (supports IEEE float32 / PCM24 / PCM16 via soundfile, with PCM16 stdlib fallback)."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if data.size == 0 or not np.isfinite(data).all():
            raise ValueError(f"Invalid or empty audio: {path}")
        return np.mean(data, axis=1).astype(np.float32), int(sr)
    except ImportError:
        with wave.open(path, "rb") as w:
            nch = w.getnchannels()
            sr = w.getframerate()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw != 2:
            raise ValueError(f"Expected PCM16 WAV (install soundfile for float/24-bit WAVs): {path}")
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            pcm = np.mean(pcm.reshape(-1, nch), axis=1)
        if pcm.size == 0 or not np.isfinite(pcm).all():
            raise ValueError(f"Invalid or empty audio: {path}")
        return pcm, sr


def _write_wav_mono(path: str, mono: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def select_deterministic_demo_ids(
    dirty_per_utt: Dict[str, Dict[str, Any]],
    clean_per_utt: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Non-cherry-picked demo selection rule:
      1. Utterance whose SECS delta (clean - dirty) is closest to the MEDIAN delta.
      2. Fixed first 2 sorted eval utterance IDs (completely independent of scores).
    """
    common_ids = sorted(set(dirty_per_utt.keys()) & set(clean_per_utt.keys()))
    if not common_ids:
        return {"median_delta_id": None, "fixed_ids": []}
    deltas = {
        uid: float(clean_per_utt[uid]["secs"]) - float(dirty_per_utt[uid]["secs"])
        for uid in common_ids
    }
    med = float(np.median(list(deltas.values())))
    median_id = min(common_ids, key=lambda uid: (abs(deltas[uid] - med), uid))
    return {
        "selection_policy": "non_cherry_picked: median_SECS_delta + first_2_sorted_eval_ids",
        "median_secs_delta": round(med, 4),
        "median_delta_id": median_id,
        "fixed_ids": common_ids[:2],
    }


def package_demo_clip(wav_paths: Sequence[str], out_wav: str, max_sec: float = 10.5) -> Optional[Dict[str, Any]]:
    """Concatenate selected eval utterances (with 0.35s silence gaps) into a <=max_sec PCM16 demo WAV."""
    chunks: List[np.ndarray] = []
    target_sr: Optional[int] = None
    total_samples = 0
    included: List[str] = []

    for p in wav_paths:
        if not os.path.isfile(p):
            continue
        y, sr = _read_wav_mono(p)
        if target_sr is None:
            target_sr = sr
        elif sr != target_sr:
            continue
        max_samples = int(round(max_sec * target_sr))
        gap = np.zeros(int(round(0.35 * target_sr)), dtype=np.float32) if chunks else np.zeros(0, dtype=np.float32)
        if total_samples + len(gap) + len(y) > max_samples:
            if not chunks:
                # Clamp an oversized first utterance cleanly with a 20ms cosine fade-out
                y = y[:max_samples].copy()
                fade = min(len(y), max(1, int(round(0.02 * target_sr))))
                y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            else:
                break
        if len(gap) > 0:
            chunks.append(gap)
            total_samples += len(gap)
        chunks.append(y)
        total_samples += len(y)
        included.append(os.path.basename(p))

    if not chunks or target_sr is None:
        return None
    merged = np.concatenate(chunks)
    _write_wav_mono(out_wav, merged, target_sr)
    return {
        "path": out_wav,
        "sample_rate": target_sr,
        "duration_sec": round(len(merged) / float(target_sr), 2),
        "included_files": included,
    }


def _load_ecapa_encoder(device: str):
    import torch  # type: ignore[import-not-found]
    import torchaudio  # type: ignore[import-not-found]

    # torchaudio >= 2.9 removed list_audio_backends(), which SpeechBrain checks at import time
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

    try:
        from speechbrain.inference.classifiers import EncoderClassifier  # type: ignore[import-not-found]
    except ImportError:
        from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]

    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="/tmp/prismclean_ecapa_eval",
        run_opts={"device": device},
    )

    def _embed(wav_path: str) -> np.ndarray:
        mono, sr = _read_wav_mono(wav_path)
        wav = torch.from_numpy(mono).unsqueeze(0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        with torch.no_grad():
            emb = clf.encode_batch(wav.to(device)).squeeze().detach().cpu().numpy().astype(np.float64)
        return emb / (float(np.linalg.norm(emb)) + 1e-12)

    return _embed


def _load_whisper_asr(model_name: str, device: str):
    import whisper  # type: ignore[import-not-found]

    model = whisper.load_model(model_name, device=device)

    def _transcribe(wav_path: str) -> str:
        res = model.transcribe(wav_path, language="en", fp16=(device == "cuda"))
        return str(res.get("text", "")).strip()

    return _transcribe


def evaluate_tier2_arms(
    benchmark_manifest_path: str,
    arm_dirs: Dict[str, str],
    out_dir: str,
    *,
    whisper_model: str = "small.en",
    baseline_arm: str = "dirty_raw",
    primary_clean_arm: str = "prismclean_core",
    device: str = "cuda",
) -> Dict[str, Any]:
    with open(benchmark_manifest_path, "r", encoding="utf-8") as f:
        bench = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    embed_fn = _load_ecapa_encoder(device)
    asr_fn = _load_whisper_asr(whisper_model, device)

    # Compute held-out target speaker centroid ONLY from disjoint eval_target_refs
    ref_embs = np.vstack([embed_fn(item["path"]) for item in bench["eval_target_refs"]])
    target_centroid = np.mean(ref_embs, axis=0)
    target_centroid /= float(np.linalg.norm(target_centroid)) + 1e-12

    arm_reports: Dict[str, Dict[str, Any]] = {}
    for arm_name, adir in arm_dirs.items():
        per_utt: Dict[str, Dict[str, Any]] = {}
        secs_list: List[float] = []
        wer_list: List[float] = []
        cer_list: List[float] = []
        clip_list: List[float] = []
        rms_list: List[float] = []

        for src in bench["eval_sources"]:
            uid = src["utt_id"]
            # Require exact <src_stem>.wav filename (no ambiguous substring matching)
            src_stem = os.path.splitext(src["filename"])[0]
            cand = os.path.join(adir, f"{src_stem}.wav")
            if not os.path.isfile(cand):
                raise FileNotFoundError(
                    f"Missing exact converted eval output {src_stem}.wav for {uid} in arm {arm_name!r} ({adir})"
                )

            emb = embed_fn(cand)
            secs = float(np.clip(np.dot(emb, target_centroid), -1.0, 1.0))
            hyp = asr_fn(cand)
            wer, cer = compute_wer_cer(src["transcript"], hyp)

            y, sr = _read_wav_mono(cand)
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-12)
            clip_rate = float(np.mean(np.abs(y) >= 0.998))

            per_utt[uid] = {
                "wav_path": cand,
                "secs": round(secs, 4),
                "wer": round(wer, 4),
                "cer": round(cer, 4),
                "rms_db": round(rms_db, 2),
                "clip_rate": round(clip_rate, 6),
                "ref_transcript": src["transcript"],
                "hyp_transcript": hyp,
            }
            secs_list.append(secs)
            wer_list.append(wer)
            cer_list.append(cer)
            clip_list.append(clip_rate)
            rms_list.append(rms_db)

        arm_reports[arm_name] = {
            "count": len(per_utt),
            "secs_mean": round(float(np.mean(secs_list)), 4),
            "secs_median": round(float(np.median(secs_list)), 4),
            "secs_std": round(float(np.std(secs_list)), 4),
            "wer_mean": round(float(np.mean(wer_list)), 4),
            "wer_median": round(float(np.median(wer_list)), 4),
            "cer_mean": round(float(np.mean(cer_list)), 4),
            "mean_clip_rate": round(float(np.mean(clip_list)), 6),
            "rms_std_db": round(float(np.std(rms_list)), 3),
            "per_utterance": per_utt,
        }

    # Paired bootstrap 95% CIs vs baseline_arm
    paired_vs_baseline: Dict[str, Any] = {}
    if baseline_arm in arm_reports:
        base_u = arm_reports[baseline_arm]["per_utterance"]
        for arm_name, rep in arm_reports.items():
            if arm_name == baseline_arm:
                continue
            cur_u = rep["per_utterance"]
            uids = sorted(set(base_u.keys()) & set(cur_u.keys()))
            paired_vs_baseline[arm_name] = {
                "secs_delta_vs_dirty": paired_bootstrap_ci(
                    [cur_u[u]["secs"] - base_u[u]["secs"] for u in uids]
                ),
                "wer_delta_vs_dirty": paired_bootstrap_ci(
                    [cur_u[u]["wer"] - base_u[u]["wer"] for u in uids]
                ),
            }

    # Non-cherry-picked 10s Before/After demo packaging
    demo_info: Dict[str, Any] = {}
    if baseline_arm in arm_reports and primary_clean_arm in arm_reports:
        sel = select_deterministic_demo_ids(
            arm_reports[baseline_arm]["per_utterance"],
            arm_reports[primary_clean_arm]["per_utterance"],
        )
        ordered_demo_ids = []
        for uid in [sel["median_delta_id"], *sel["fixed_ids"]]:
            if uid and uid not in ordered_demo_ids:
                ordered_demo_ids.append(uid)
        demo_dir = os.path.join(out_dir, "demo_samples_10s")
        os.makedirs(demo_dir, exist_ok=True)
        # Choose a single shared utterance prefix (<=10.5s on baseline_arm) so all arms compare identical sentences
        base_demo_ids: List[str] = []
        acc_sec = 0.0
        for uid in ordered_demo_ids:
            if uid not in arm_reports[baseline_arm]["per_utterance"]:
                continue
            y_b, sr_b = _read_wav_mono(arm_reports[baseline_arm]["per_utterance"][uid]["wav_path"])
            dur_b = len(y_b) / float(sr_b)
            gap_b = 0.35 if base_demo_ids else 0.0
            if base_demo_ids and acc_sec + gap_b + dur_b > 10.5:
                break
            base_demo_ids.append(uid)
            acc_sec += gap_b + dur_b
        packaged: Dict[str, Any] = {}
        for arm_name, rep in arm_reports.items():
            wavs = [rep["per_utterance"][uid]["wav_path"] for uid in base_demo_ids if uid in rep["per_utterance"]]
            packaged[arm_name] = package_demo_clip(
                wavs, os.path.join(demo_dir, f"demo_{arm_name}_10s.wav"), max_sec=10.5
            )
        demo_info = {
            "selection": sel,
            "primary_clean_arm": primary_clean_arm,
            "ordered_demo_ids": base_demo_ids,
            "files": packaged,
        }

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluators": {
            "speaker_similarity": "speechbrain/spkrec-ecapa-voxceleb (independent ECAPA-TDNN)",
            "asr": f"openai-whisper ({whisper_model})",
        },
        "statistical_scope_note": (
            "Paired bootstrap 95% CIs quantify utterance-level sampling uncertainty conditional "
            "on a single trained checkpoint and diffusion inference draw per arm; they do NOT "
            "capture cross-seed training or diffusion sampling variance."
        ),
        "baseline_arm": baseline_arm,
        "arms": arm_reports,
        "paired_bootstrap_vs_baseline": paired_vs_baseline,
        "demo_samples": demo_info,
    }
    report_json = os.path.join(out_dir, "tier2_gpu_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # Markdown summary table
    md_lines = [
        "## Tier 2 — Downstream Seed-VC Fine-Tuning Ablation (LibriTTS-R, CC BY 4.0)",
        "",
        "| Arm | Speaker Sim (ECAPA SECS ↑) | SECS Δ vs Dirty (95% CI) | WER ↓ | WER Δ vs Dirty (95% CI) | Clip Rate ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, rep in arm_reports.items():
        pb = paired_vs_baseline.get(arm_name)
        secs_d = (
            f"{pb['secs_delta_vs_dirty']['mean_delta']:+.4f} "
            f"[{pb['secs_delta_vs_dirty']['ci95_low']:+.4f}, {pb['secs_delta_vs_dirty']['ci95_high']:+.4f}]"
            if pb
            else "baseline"
        )
        wer_d = (
            f"{pb['wer_delta_vs_dirty']['mean_delta']:+.4f} "
            f"[{pb['wer_delta_vs_dirty']['ci95_low']:+.4f}, {pb['wer_delta_vs_dirty']['ci95_high']:+.4f}]"
            if pb
            else "baseline"
        )
        md_lines.append(
            f"| `{arm_name}` | {rep['secs_mean']:.4f} ± {rep['secs_std']:.4f} | {secs_d} | "
            f"{rep['wer_mean']*100:.2f}% | {wer_d} | {rep['mean_clip_rate']*100:.4f}% |"
        )
    md_path = os.path.join(out_dir, "tier2_gpu_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent GPU evaluation for Phase 3 downstream ablation.")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_manifest.json")
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        help="Arm mapping as name=/path/to/converted_wavs (repeatable)",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for reports and 10s demos")
    parser.add_argument("--primary-clean-arm", default="prismclean_core", help="Primary clean arm for non-cherry-picked demo selection")
    parser.add_argument("--whisper-model", default="small.en")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    arm_dirs: Dict[str, str] = {}
    for entry in args.arm:
        if "=" not in entry:
            parser.error(f"Expected --arm name=/path, got {entry!r}")
        name, path = entry.split("=", 1)
        arm_dirs[name.strip()] = os.path.abspath(path.strip())

    evaluate_tier2_arms(
        args.benchmark,
        arm_dirs,
        args.out_dir,
        whisper_model=args.whisper_model,
        primary_clean_arm=args.primary_clean_arm,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
