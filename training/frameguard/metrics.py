"""
Paper-grade frame localization, boundary preservation, calibration, and
grouped-cluster bootstrap evaluation metrics for FrameGuard v2.0.

Pure Python + NumPy so the full evaluation suite runs identically on local CPU
and Colab GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import math
import numpy as np

from prismclean.frameguard.boundaries import decode_vocal_boundaries
from prismclean.frameguard.contract import (
    DEFECT_HEAD_INDICES,
    TARGET_NAMES,
    VOCAL_ACTIVITY_INDEX,
)


def compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Exact tie-safe pure-NumPy Average Precision (PR-AUC), matching scikit-learn's
    `average_precision_score` by evaluating precision/recall only at distinct
    descending score thresholds so tied predictions are order-invariant.
    """
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]

    # Distinct score group ends (all tied scores evaluated together at the group tail)
    distinct = np.flatnonzero(np.diff(ys_sorted))
    thresh_idxs = np.r_[distinct, len(yt_sorted) - 1]

    tps = np.cumsum(yt_sorted == 1)[thresh_idxs]
    fps = (thresh_idxs + 1) - tps
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / float(n_pos)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    threshold: float = 0.5,
    n_ece_bins: int = 10,
) -> Dict[str, float]:
    """Compute masked Precision, Recall, F1, PR-AUC (AP), Brier score, and ECE."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64).reshape(-1) > 0.5
        yt = yt[m]
        yp = yp[m]
    if len(yt) == 0:
        return {
            "n_valid": 0,
            "n_pos": 0,
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "ap": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
        }

    yb = (yt >= 0.5).astype(np.int32)
    pred = (yp >= threshold).astype(np.int32)
    tp = int(np.sum((pred == 1) & (yb == 1)))
    fp = int(np.sum((pred == 1) & (yb == 0)))
    fn = int(np.sum((pred == 0) & (yb == 1)))

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ap = compute_average_precision(yb, yp)
    brier = float(np.mean((yp - yb) ** 2))

    # Expected Calibration Error (ECE)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    n_all = float(len(yb))
    for b_i in range(n_ece_bins):
        lo, hi = edges[b_i], edges[b_i + 1]
        in_bin = (yp >= lo) & (yp <= hi if b_i == n_ece_bins - 1 else yp < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            conf = float(np.mean(yp[in_bin]))
            acc = float(np.mean(yb[in_bin]))
            ece += (cnt / n_all) * abs(acc - conf)

    return {
        "n_valid": int(len(yb)),
        "n_pos": int(np.sum(yb == 1)),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "ap": round(ap, 4) if math.isfinite(ap) else float("nan"),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
    }


def evaluate_multitask_frames(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    validity_mask: np.ndarray,
    *,
    thresholds: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    Evaluate all 5 factorized heads [N_frames, 5], reporting per-class metrics
    plus Defect Macro-F1 / Macro-AP strictly over defect heads (indices 1..4)
    so dominant vocal/background frames never inflate defect scores.
    """
    th = thresholds or {}
    per_head: Dict[str, Dict[str, float]] = {}
    defect_f1s: List[float] = []
    defect_aps: List[float] = []

    for idx, name in enumerate(TARGET_NAMES):
        res = compute_binary_classification_metrics(
            y_true[:, idx],
            y_prob[:, idx],
            validity_mask[:, idx],
            threshold=float(th.get(name, 0.5)),
        )
        per_head[name] = res
        if idx in DEFECT_HEAD_INDICES and res["n_pos"] > 0:
            defect_f1s.append(res["f1"])
            if math.isfinite(res["ap"]):
                defect_aps.append(res["ap"])

    return {
        "per_head": per_head,
        "defect_macro_f1": round(float(np.mean(defect_f1s)), 4) if defect_f1s else float("nan"),
        "defect_macro_ap": round(float(np.mean(defect_aps)), 4) if defect_aps else float("nan"),
        "vocal_activity_f1": per_head["vocal_activity"]["f1"],
        "vocal_activity_ap": per_head["vocal_activity"]["ap"],
    }


def evaluate_boundary_preservation(
    pred_p_vocal_list: Sequence[np.ndarray],
    gt_vocal_spans_sec: Sequence[Tuple[float, float]],
    durations_sec: Sequence[float],
    *,
    enter_thresh: float = 0.50,
    exit_thresh: float = 0.30,
    trim_pad_sec: float = 0.06,
    min_speech_frames: int = 2,
    min_gap_frames: int = 15,
    weak_consonant_window_ms: float = 80.0,
) -> Dict[str, Any]:
    """
    Evaluate boundary preservation BOTH BEFORE (raw detected) AND AFTER safety
    collar (`trim_pad_sec`), explicitly counting missed utterances and false
    internal splits.
    """
    if not (len(pred_p_vocal_list) == len(gt_vocal_spans_sec) == len(durations_sec)):
        raise ValueError("Boundary evaluation inputs must have matching lengths.")

    ref_sr = 1000

    def _summarize(use_padded: bool) -> Dict[str, float]:
        onset_errs_abs: List[float] = []
        offset_errs_abs: List[float] = []
        onset_bias: List[float] = []
        offset_bias: List[float] = []
        head_losses: List[float] = []
        tail_losses: List[float] = []
        weak_onset_preserved = 0
        weak_offset_preserved = 0
        missed = 0
        false_splits = 0
        tot_vocal_sec = 0.0
        tot_vocal_lost_sec = 0.0
        tot_edge_nonvocal_sec = 0.0
        tot_edge_removed_sec = 0.0
        n_with_vocal = 0

        for probs, (gt_s, gt_e), dur in zip(
            pred_p_vocal_list, gt_vocal_spans_sec, durations_sec
        ):
            gt_v = max(0.0, gt_e - gt_s)
            if gt_v <= 0.0:
                continue
            n_with_vocal += 1
            n_samp = max(1, int(round(dur * ref_sr)))
            dec = decode_vocal_boundaries(
                probs,
                sr=ref_sr,
                n_samples=n_samp,
                enter_thresh=enter_thresh,
                exit_thresh=exit_thresh,
                min_speech_frames=min_speech_frames,
                min_gap_frames=min_gap_frames,
                trim_pad_sec=trim_pad_sec,
            )
            if not dec.has_vocal:
                missed += 1
                # Count missed utterance as full vocal loss in aggregate safety accounting
                # (while conservative fallback preserves raw clip in production, missed detection
                # fails the detector benchmark!).
                tot_vocal_sec += gt_v
                tot_vocal_lost_sec += gt_v
                head_losses.append(gt_v * 1000.0)
                tail_losses.append(gt_v * 1000.0)
                tot_edge_nonvocal_sec += max(0.0, gt_s) + max(0.0, dur - gt_e)
                continue

            if len(dec.spans_frames) > 1:
                false_splits += 1

            pred_s = (dec.kept_start_samp if use_padded else dec.detected_start_samp) / float(ref_sr)
            pred_e = (dec.kept_end_samp if use_padded else dec.detected_end_samp) / float(ref_sr)

            ob = (pred_s - gt_s) * 1000.0
            eb = (pred_e - gt_e) * 1000.0
            onset_bias.append(ob)
            offset_bias.append(eb)
            onset_errs_abs.append(abs(ob))
            offset_errs_abs.append(abs(eb))

            hl = max(0.0, min(gt_e, pred_s) - gt_s)
            tl = max(0.0, gt_e - max(gt_s, pred_e))
            hl_ms = hl * 1000.0
            tl_ms = tl * 1000.0
            head_losses.append(hl_ms)
            tail_losses.append(tl_ms)

            if hl_ms <= 0.5 * weak_consonant_window_ms:
                weak_onset_preserved += 1
            if tl_ms <= 0.5 * weak_consonant_window_ms:
                weak_offset_preserved += 1

            tot_vocal_sec += gt_v
            tot_vocal_lost_sec += min(gt_v, hl + tl)

            head_nv = max(0.0, gt_s)
            tail_nv = max(0.0, dur - gt_e)
            tot_edge_nonvocal_sec += head_nv + tail_nv
            tot_edge_removed_sec += min(head_nv, pred_s) + min(tail_nv, max(0.0, dur - pred_e))

        if n_with_vocal == 0:
            return {"n_utterances": 0}

        return {
            "n_utterances": n_with_vocal,
            "missed_utterance_rate": round(missed / float(n_with_vocal), 4),
            "false_internal_split_rate": round(false_splits / float(n_with_vocal), 4),
            "onset_mae_ms": round(float(np.mean(onset_errs_abs)), 2) if onset_errs_abs else float("nan"),
            "offset_mae_ms": round(float(np.mean(offset_errs_abs)), 2) if offset_errs_abs else float("nan"),
            "signed_onset_bias_ms": round(float(np.mean(onset_bias)), 2) if onset_bias else float("nan"),
            "signed_offset_bias_ms": round(float(np.mean(offset_bias)), 2) if offset_bias else float("nan"),
            "head_loss_mean_ms": round(float(np.mean(head_losses)), 2),
            "head_loss_p95_ms": round(float(np.percentile(head_losses, 95)), 2),
            "tail_loss_mean_ms": round(float(np.mean(tail_losses)), 2),
            "tail_loss_p95_ms": round(float(np.percentile(tail_losses, 95)), 2),
            "vocal_loss_rate": round(tot_vocal_lost_sec / max(tot_vocal_sec, 1e-9), 5),
            "contamination_removed_rate": round(tot_edge_removed_sec / max(tot_edge_nonvocal_sec, 1e-9), 4),
            "weak_onset_retention_rate": round(weak_onset_preserved / float(n_with_vocal), 4),
            "weak_offset_retention_rate": round(weak_offset_preserved / float(n_with_vocal), 4),
        }

    return {
        "raw_pre_collar": _summarize(use_padded=False),
        "padded_post_collar": _summarize(use_padded=True),
        "config": {
            "enter_thresh": enter_thresh,
            "exit_thresh": exit_thresh,
            "trim_pad_sec": trim_pad_sec,
        },
    }


def paired_cluster_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    group_ids: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Paired cluster bootstrap for scalar metric difference (B - A) grouped by
    recording/speaker/song ID.
    """
    if not (len(scores_a) == len(scores_b) == len(group_ids)):
        raise ValueError("scores_a, scores_b, and group_ids must have identical length.")
    if len(scores_a) == 0:
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_groups": 0}

    grouped_diffs: Dict[str, List[float]] = {}
    for a, b, gid in zip(scores_a, scores_b, group_ids):
        grouped_diffs.setdefault(str(gid), []).append(float(b) - float(a))

    group_means = np.array([float(np.mean(v)) for v in grouped_diffs.values()], dtype=np.float64)
    n_g = len(group_means)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_resamples, n_g))
    boot_means = np.mean(group_means[idx], axis=1)

    return {
        "mean_diff": round(float(np.mean(group_means)), 5),
        "ci95_lo": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boot_means, 97.5)), 5),
        "n_groups": n_g,
    }


def paired_cluster_bootstrap_pooled_defect_f1_diff(
    y_true_list: Sequence[np.ndarray],
    y_prob_a_list: Sequence[np.ndarray],
    y_prob_b_list: Sequence[np.ndarray],
    validity_list: Sequence[np.ndarray],
    group_ids: Sequence[str],
    *,
    head_indices: Sequence[int] = DEFECT_HEAD_INDICES,
    threshold: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Paired cluster bootstrap that recomputes the EXACT primary pooled-frame
    Macro-F1 statistic inside every speaker/recording-grouped resample using
    per-group (TP, FP, FN) sufficient statistics (fast & exact!).
    """
    n_items = len(y_true_list)
    if not (n_items == len(y_prob_a_list) == len(y_prob_b_list) == len(validity_list) == len(group_ids)):
        raise ValueError("All input sequences must have identical length.")
    if n_items == 0:
        return {"point_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_groups": 0}

    heads = list(head_indices)
    k = len(heads)
    # Accumulate [TP, FP, FN] per group for model A and model B
    group_order = sorted({str(g) for g in group_ids})
    g2i = {g: i for i, g in enumerate(group_order)}
    n_g = len(group_order)
    stats_a = np.zeros((n_g, k, 3), dtype=np.float64)
    stats_b = np.zeros((n_g, k, 3), dtype=np.float64)

    for yt, pa, pb, vm, gid in zip(y_true_list, y_prob_a_list, y_prob_b_list, validity_list, group_ids):
        gi = g2i[str(gid)]
        for hi, col in enumerate(heads):
            m = vm[:, col] > 0.5
            if not np.any(m):
                continue
            y = yt[m, col] >= 0.5
            a = pa[m, col] >= threshold
            b = pb[m, col] >= threshold
            stats_a[gi, hi, 0] += float(np.sum(a & y))
            stats_a[gi, hi, 1] += float(np.sum(a & (~y)))
            stats_a[gi, hi, 2] += float(np.sum((~a) & y))
            stats_b[gi, hi, 0] += float(np.sum(b & y))
            stats_b[gi, hi, 1] += float(np.sum(b & (~y)))
            stats_b[gi, hi, 2] += float(np.sum((~b) & y))

    def _macro_f1(stat_sum: np.ndarray) -> float:
        # stat_sum: [k, 3] (TP, FP, FN)
        f1s = []
        for hi in range(k):
            tp, fp, fn = stat_sum[hi]
            if (tp + fn) <= 0.0:
                continue
            denom = 2.0 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
        return float(np.mean(f1s)) if f1s else float("nan")

    point_a = _macro_f1(np.sum(stats_a, axis=0))
    point_b = _macro_f1(np.sum(stats_b, axis=0))
    point_diff = point_b - point_a

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        draw = rng.integers(0, n_g, size=n_g)
        fa = _macro_f1(np.sum(stats_a[draw], axis=0))
        fb = _macro_f1(np.sum(stats_b[draw], axis=0))
        if math.isfinite(fa) and math.isfinite(fb):
            diffs.append(fb - fa)

    if not diffs:
        return {"point_diff": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_groups": n_g}

    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "point_diff": round(float(point_diff), 5),
        "ci95_lo": round(float(np.percentile(arr, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(arr, 97.5)), 5),
        "n_groups": n_g,
    }
