#!/usr/bin/env python3
"""
Phase 3 Tier 1 Evaluation — Data Quality Gate Detection, Honest Edge-Trimming
Audit, and Acoustic Hygiene (zero heavy ML deps; runs locally on Mac and Colab).

Evaluates a PrismClean run manifest against benchmark_manifest.json at the
source-file level so silent VAD drops are properly accounted for:
  - Corrupted source file is "caught" (TP) iff ZERO slices survive as kept.
  - Corrupted source file is "leaked" (FN) if ANY slice survives as kept.
  - Clean source file is "retained" (TN) iff >=1 slice survives as kept.
  - Clean source file is "false positive" (FP) iff ZERO slices survive as kept.

Honest edge-trimming audit on `clean_dirty_edges` (no heuristic speech-bound fabrication):
  - Reports full denominator: total `clean_dirty_edges` files, how many were retained
    intact (1 slice), split into multiple slices (reporting exact interior gap removed),
    or dropped/quarantined.
  - Measures exact fraction of injected head/tail noise padding removed.
  - Measures exact encroachment into the original uncorrupted LibriTTS-R clip
    [orig_clip_start_samp, orig_clip_end_samp) (an honest upper bound on any
    boundary trimming, since LibriTTS-R clips contain small natural leading/trailing
    silence; true speech intelligibility is evaluated independently via Whisper WER).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
import wave
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from prismclean.core.review import load_and_validate_manifest, resolve_effective_decisions


def _wav_rms_and_clip(path: str) -> tuple[float, float]:
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2 or not raw:
        return -120.0, 0.0
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch > 1:
        mid = np.mean(pcm.reshape(-1, nch), axis=1)
    else:
        mid = pcm
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(mid ** 2))) + 1e-12)
    clip_rate = float(np.mean(np.abs(pcm) >= 0.998))
    return rms_db, clip_rate


def evaluate_tier1(
    benchmark_manifest_path: str,
    prismclean_run_path: str,
    *,
    arm_name: str = "prismclean",
    use_overrides: bool = True,
) -> Dict[str, Any]:
    with open(benchmark_manifest_path, "r", encoding="utf-8") as f:
        bench = json.load(f)

    pc_manifest = load_and_validate_manifest(prismclean_run_path)
    decisions, _ = resolve_effective_decisions(pc_manifest, use_overrides=use_overrides)

    by_source: Dict[str, List[Any]] = defaultdict(list)
    for d in decisions:
        src_name = d.record.get("source", "")
        by_source[src_name].append(d)

    tp = fp = tn = fn = 0
    per_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "caught": 0, "kept": 0})
    leaked_corrupted: List[Dict[str, Any]] = []
    dropped_clean: List[Dict[str, Any]] = []

    # Honest edge-trimming metrics over ALL clean_dirty_edges files
    total_dirty_edges = 0
    retained_intact_edges = 0
    retained_split_edges = 0
    dropped_dirty_edges = 0
    noise_removed_ratios: List[float] = []
    head_orig_encroach_ms: List[float] = []
    tail_orig_encroach_ms: List[float] = []
    interior_gap_removed_ms: List[float] = []

    raw_rms_list: List[float] = []
    raw_clip_list: List[float] = []
    kept_rms_list: List[float] = []
    kept_clip_list: List[float] = []

    for item in bench["dirty_raw"]:
        fname = item["filename"]
        cat = item["category"]
        is_bad = bool(item["is_corrupted"])
        per_cat[cat]["total"] += 1

        if os.path.isfile(item["path"]):
            r_rms, r_clip = _wav_rms_and_clip(item["path"])
            raw_rms_list.append(r_rms)
            raw_clip_list.append(r_clip)

        file_decs = by_source.get(fname, [])
        kept_decs = [d for d in file_decs if d.effective_status == "keep"]

        for kd in kept_decs:
            if kd.artifact_path and os.path.isfile(kd.artifact_path):
                k_rms, k_clip = _wav_rms_and_clip(kd.artifact_path)
                kept_rms_list.append(k_rms)
                kept_clip_list.append(k_clip)

        if is_bad:
            if len(kept_decs) == 0:
                tp += 1
                per_cat[cat]["caught"] += 1
            else:
                fn += 1
                per_cat[cat]["kept"] += 1
                leaked_corrupted.append(
                    {
                        "filename": fname,
                        "category": cat,
                        "kept_slice_ids": [d.record_id for d in kept_decs],
                        "speaker_id": item.get("speaker_id"),
                    }
                )
        else:
            if len(kept_decs) >= 1:
                tn += 1
                per_cat[cat]["kept"] += 1
            else:
                fp += 1
                per_cat[cat]["caught"] += 1
                dropped_clean.append(
                    {
                        "filename": fname,
                        "category": cat,
                        "reasons": [r for d in file_decs for r in d.original_reasons] or ["vad_dropped"],
                    }
                )

        # Honest edge-trimming audit accounting for 100% of clean_dirty_edges files
        if cat == "clean_dirty_edges" and item.get("edge_bounds"):
            total_dirty_edges += 1
            if not kept_decs:
                dropped_dirty_edges += 1
            else:
                eb = item["edge_bounds"]
                src_sr = float(eb["sample_rate"])
                inj_head_sec = eb["injected_head_samp"] / src_sr
                inj_tail_sec = eb["injected_tail_samp"] / src_sr
                orig_clip_s = eb["orig_clip_start_samp"] / src_sr
                orig_clip_e = eb["orig_clip_end_samp"] / src_sr
                total_sec = eb["total_samp"] / src_sr

                # Sort kept spans chronologically; explicitly account for any interior deletions!
                spans = []
                for kd in kept_decs:
                    meta = kd.record.get("metadata") or {}
                    ana_sr = float(meta.get("sample_rate") or src_sr)
                    s_sec = int(meta.get("trimmed_start_samp", 0)) / ana_sr
                    e_sec = int(meta.get("trimmed_end_samp", 0)) / ana_sr
                    spans.append((s_sec, e_sec))
                spans.sort()

                if len(spans) == 1 and len(file_decs) == 1:
                    retained_intact_edges += 1
                else:
                    retained_split_edges += 1
                    gap_sec = 0.0
                    for idx in range(len(spans) - 1):
                        gap_sec += max(0.0, spans[idx + 1][0] - spans[idx][1])
                    interior_gap_removed_ms.append(gap_sec * 1000.0)

                first_s = spans[0][0]
                last_e = spans[-1][1]
                head_noise_removed = min(inj_head_sec, max(0.0, first_s))
                tail_noise_removed = min(inj_tail_sec, max(0.0, total_sec - last_e))
                total_inj = inj_head_sec + inj_tail_sec
                if total_inj > 1e-6:
                    noise_removed_ratios.append((head_noise_removed + tail_noise_removed) / total_inj)

                # Exact encroachment inside original uncorrupted LibriTTS-R clip boundaries
                head_enc_ms = max(0.0, (first_s - orig_clip_s) * 1000.0)
                tail_enc_ms = max(0.0, (orig_clip_e - last_e) * 1000.0)
                head_orig_encroach_ms.append(head_enc_ms)
                tail_orig_encroach_ms.append(tail_enc_ms)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr_clean = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    acoust_cats = ("hard_clipping", "wide_stereo_bleed", "low_mid_rumble", "broadband_noise_breath")
    acoust_tot = sum(per_cat[c]["total"] for c in acoust_cats)
    acoust_caught = sum(per_cat[c]["caught"] for c in acoust_cats)
    acoust_recall = acoust_caught / acoust_tot if acoust_tot > 0 else 0.0

    imp_tot = per_cat["off_speaker_impostor"]["total"]
    imp_caught = per_cat["off_speaker_impostor"]["caught"]
    imp_recall = imp_caught / imp_tot if imp_tot > 0 else 0.0

    category_summary = {}
    for cat, st in sorted(per_cat.items()):
        rate = st["caught"] / st["total"] if st["total"] > 0 else 0.0
        category_summary[cat] = {
            **st,
            "quarantine_or_drop_rate": round(rate, 4),
        }

    trim_audit = {
        "total_clean_dirty_edges": total_dirty_edges,
        "retained_intact_single_slice": retained_intact_edges,
        "retained_split_or_partial": retained_split_edges,
        "dropped_or_quarantined": dropped_dirty_edges,
        "mean_injected_padding_removed_pct": round(float(np.mean(noise_removed_ratios)) * 100.0, 2)
        if noise_removed_ratios
        else None,
        "median_injected_padding_removed_pct": round(float(np.median(noise_removed_ratios)) * 100.0, 2)
        if noise_removed_ratios
        else None,
        "mean_head_orig_clip_encroachment_ms": round(float(np.mean(head_orig_encroach_ms)), 2)
        if head_orig_encroach_ms
        else None,
        "mean_tail_orig_clip_encroachment_ms": round(float(np.mean(tail_orig_encroach_ms)), 2)
        if tail_orig_encroach_ms
        else None,
        "max_orig_clip_encroachment_ms": round(
            float(max(max(head_orig_encroach_ms), max(tail_orig_encroach_ms))), 2
        )
        if head_orig_encroach_ms
        else None,
        "mean_interior_gap_removed_ms_on_splits": round(float(np.mean(interior_gap_removed_ms)), 2)
        if interior_gap_removed_ms
        else 0.0,
        "note": (
            "Encroachment measures trimming inside the original uncorrupted LibriTTS-R clip boundaries "
            "(an upper bound on speech trimming, since original clips may contain natural edge silence). "
            "True speech intelligibility is independently measured by Whisper WER in Tier 2."
        ),
    }

    hygiene = {
        "dirty_raw_rms_std_db": round(float(np.std(raw_rms_list)), 3) if raw_rms_list else None,
        "kept_rms_std_db": round(float(np.std(kept_rms_list)), 3) if kept_rms_list else None,
        "dirty_raw_mean_clip_rate": round(float(np.mean(raw_clip_list)), 6) if raw_clip_list else None,
        "kept_mean_clip_rate": round(float(np.mean(kept_clip_list)), 6) if kept_clip_list else None,
        "kept_max_clip_rate": round(float(np.max(kept_clip_list)), 6) if kept_clip_list else None,
    }

    return {
        "arm_name": arm_name,
        "benchmark_manifest": os.path.abspath(benchmark_manifest_path),
        "prismclean_manifest": pc_manifest.manifest_path,
        "speaker_filter_config": (pc_manifest.raw.get("adapter_config") or {}).get("speaker_filter"),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "overall_precision": round(precision, 4),
            "overall_recall": round(recall, 4),
            "overall_f1": round(f1, 4),
            "clean_false_positive_rate": round(fpr_clean, 4),
            "acoustic_defect_recall": round(acoust_recall, 4),
            "off_speaker_impostor_recall": round(imp_recall, 4),
        },
        "by_category": category_summary,
        "trim_boundary_audit": trim_audit,
        "signal_hygiene": hygiene,
        "leaked_corrupted_files": leaked_corrupted,
        "dropped_clean_files": dropped_clean,
    }


def format_tier1_markdown(reports: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "## Tier 1 — Quality Gate Detection & Edge-Trimming Audit (LibriTTS-R, CC BY 4.0)",
        "",
        "| Arm | Acoustic Defect Recall | Off-Speaker Recall | Overall F1 | Clean FPR | Dirty-Edge Retained (Intact/Split/Drop) | Injected Padding Removed | Orig-Clip Boundary Encroachment (Head / Tail) | Kept RMS Std |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        m = r["metrics"]
        t = r["trim_boundary_audit"]
        h = r["signal_hygiene"]
        edge_cov = f"{t['retained_intact_single_slice']}/{t['retained_split_or_partial']}/{t['dropped_or_quarantined']} (of {t['total_clean_dirty_edges']})"
        noise_txt = f"{t['mean_injected_padding_removed_pct']:.1f}%" if t["mean_injected_padding_removed_pct"] is not None else "-"
        enc_txt = (
            f"{t['mean_head_orig_clip_encroachment_ms']:.1f}ms / {t['mean_tail_orig_clip_encroachment_ms']:.1f}ms"
            if t["mean_head_orig_clip_encroachment_ms"] is not None
            else "-"
        )
        rms_txt = f"{h['kept_rms_std_db']:.2f} dB" if h["kept_rms_std_db"] is not None else "-"
        lines.append(
            f"| `{r['arm_name']}` | {m['acoustic_defect_recall']*100:.1f}% | "
            f"{m['off_speaker_impostor_recall']*100:.1f}% | {m['overall_f1']:.3f} | "
            f"{m['clean_false_positive_rate']*100:.1f}% | {edge_cov} | {noise_txt} | {enc_txt} | {rms_txt} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate PrismClean Tier 1 detection & edge-trimming metrics.")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark_manifest.json")
    parser.add_argument("--run", required=True, help="Path to PrismClean run dir or manifest.json")
    parser.add_argument("--arm", default="prismclean", help="Label for this evaluation arm")
    parser.add_argument("--out", required=True, help="Output path for tier1_report.json")
    args = parser.parse_args(argv)

    rep = evaluate_tier1(args.benchmark, args.run, arm_name=args.arm)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(format_tier1_markdown([rep]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
