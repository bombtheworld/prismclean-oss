"""
Risk-Controlled Vocal Boundary Decoder for FrameGuard v2.0.

Key safety invariants:
1. Trimming boundaries are derived EXCLUSIVELY from `p_vocal` (Head A — vocal
   activity), NEVER from `clean_vocal` or defect heads. Damaged vocal peaks,
   hiss-overlapped weak consonants, and breathy phrases are preserved for review
   or quarantine rather than silently mutilated.
2. Uses dual-threshold hysteresis (`enter_thresh >= exit_thresh`) + gap closing
   (`min_gap_frames`) + PrismClean's non-destructive safety collar (`trim_pad_sec`,
   default 60 ms) to protect weak onset/offset consonants and phrase tails.
3. Maps frame boundaries back to original sample coordinates using exact integer
   rational math (`frames_to_sample_bounds`), matching PrismClean's reversible
   manifest metadata contract.
4. Includes a validation-set risk-controlled operating-point calibrator solving:
       max_theta ContaminationRemoved(theta)  s.t.  VocalLossRate(theta) <= epsilon
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    frames_to_sample_bounds,
)


@dataclass(frozen=True)
class BoundaryDecodeResult:
    """Reversible sample-accurate trimming decision derived from p_vocal."""

    has_vocal: bool
    trimmed: bool
    detected_start_frame: int
    detected_end_frame: int
    detected_start_samp: int
    detected_end_samp: int
    kept_start_samp: int
    kept_end_samp: int
    trim_head_samp: int
    trim_tail_samp: int
    actual_trim_pad_head_samp: int
    actual_trim_pad_tail_samp: int
    spans_frames: Tuple[Tuple[int, int], ...]
    enter_thresh: float
    exit_thresh: float
    trim_pad_sec: float


def hysteresis_active_mask(
    p_vocal: np.ndarray,
    *,
    enter_thresh: float = 0.50,
    exit_thresh: float = 0.30,
    min_speech_frames: int = 2,
    min_gap_frames: int = 15,
) -> np.ndarray:
    """
    Convert frame-level vocal probabilities p_vocal in [0, 1] into a binary active
    mask using symmetric hysteresis (enter on >= enter_thresh, expand outward while
    >= exit_thresh), closing short internal gaps (< min_gap_frames), and dropping
    isolated spikes shorter than min_speech_frames.
    """
    probs = np.asarray(p_vocal, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError(f"p_vocal must be 1D, got shape {probs.shape}")
    if not (0.0 <= exit_thresh <= enter_thresh <= 1.0):
        raise ValueError(
            f"Require 0 <= exit_thresh ({exit_thresh}) <= enter_thresh ({enter_thresh}) <= 1"
        )
    n = len(probs)
    if n == 0:
        return np.zeros(0, dtype=bool)

    # Seed islands where p_vocal >= enter_thresh, then expand left/right while >= exit_thresh.
    # Bidirectional expansion is critical so weak onset consonants (/s/, /f/) ramping up
    # before the vowel peak are retained just like phrase-ending tails.
    seeds = probs >= enter_thresh
    above_exit = probs >= exit_thresh
    mask = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if above_exit[i]:
            j = i
            has_seed = False
            while j < n and above_exit[j]:
                if seeds[j]:
                    has_seed = True
                j += 1
            if has_seed and (j - i) >= max(1, int(min_speech_frames)):
                mask[i:j] = True
            i = j
        else:
            i += 1

    # Close brief internal pauses/dips shorter than min_gap_frames
    gap_lim = max(1, int(min_gap_frames))
    i = 0
    while i < n:
        if not mask[i]:
            j = i
            while j < n and not mask[j]:
                j += 1
            if i > 0 and j < n and (j - i) < gap_lim:
                mask[i:j] = True
            i = j
        else:
            i += 1

    return mask


def decode_vocal_boundaries(
    p_vocal: np.ndarray,
    sr: int,
    n_samples: int,
    *,
    enter_thresh: float = 0.50,
    exit_thresh: float = 0.30,
    min_speech_frames: int = 2,
    min_gap_frames: int = 15,
    trim_pad_sec: float = 0.06,
    min_kept_sec: float = 0.0,
) -> BoundaryDecodeResult:
    """
    Decode head/tail trimming boundaries strictly from `p_vocal` and map back to
    exact integer sample offsets on the original `sr` waveform with safety collar.

    If no vocal activity is detected or keeping the trimmed region would drop below
    `min_kept_sec`, falls back conservatively to preserving the full [0, n_samples)
    slice (never silently destroys audio).
    """
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError(f"n_samples must be a non-negative integer, got {n_samples!r}")
    if trim_pad_sec < 0.0 or not math.isfinite(trim_pad_sec):
        raise ValueError(f"trim_pad_sec must be finite and >= 0, got {trim_pad_sec!r}")

    mask = hysteresis_active_mask(
        p_vocal,
        enter_thresh=enter_thresh,
        exit_thresh=exit_thresh,
        min_speech_frames=min_speech_frames,
        min_gap_frames=min_gap_frames,
    )

    if len(mask) == 0 or not np.any(mask) or n_samples == 0:
        return BoundaryDecodeResult(
            has_vocal=False,
            trimmed=False,
            detected_start_frame=0,
            detected_end_frame=len(mask),
            detected_start_samp=0,
            detected_end_samp=n_samples,
            kept_start_samp=0,
            kept_end_samp=n_samples,
            trim_head_samp=0,
            trim_tail_samp=0,
            actual_trim_pad_head_samp=0,
            actual_trim_pad_tail_samp=0,
            spans_frames=(),
            enter_thresh=enter_thresh,
            exit_thresh=exit_thresh,
            trim_pad_sec=trim_pad_sec,
        )

    # Extract contiguous frame spans
    spans: List[Tuple[int, int]] = []
    i = 0
    nf = len(mask)
    while i < nf:
        if mask[i]:
            j = i
            while j < nf and mask[j]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1

    det_f_start = spans[0][0]
    det_f_end = spans[-1][1]
    det_s, det_e = frames_to_sample_bounds(det_f_start, det_f_end, sr, n_samples)

    pad_samp = max(0, int(round(trim_pad_sec * sr)))
    kept_s = max(0, det_s - pad_samp)
    kept_e = min(n_samples, det_e + pad_samp)

    min_kept_samp = max(0, int(round(min_kept_sec * sr)))
    if (kept_e - kept_s) < min_kept_samp:
        return BoundaryDecodeResult(
            has_vocal=True,
            trimmed=False,
            detected_start_frame=det_f_start,
            detected_end_frame=det_f_end,
            detected_start_samp=det_s,
            detected_end_samp=det_e,
            kept_start_samp=0,
            kept_end_samp=n_samples,
            trim_head_samp=0,
            trim_tail_samp=0,
            actual_trim_pad_head_samp=det_s,
            actual_trim_pad_tail_samp=max(0, n_samples - det_e),
            spans_frames=tuple(spans),
            enter_thresh=enter_thresh,
            exit_thresh=exit_thresh,
            trim_pad_sec=trim_pad_sec,
        )

    return BoundaryDecodeResult(
        has_vocal=True,
        trimmed=(kept_s > 0 or kept_e < n_samples),
        detected_start_frame=det_f_start,
        detected_end_frame=det_f_end,
        detected_start_samp=det_s,
        detected_end_samp=det_e,
        kept_start_samp=kept_s,
        kept_end_samp=kept_e,
        trim_head_samp=kept_s,
        trim_tail_samp=max(0, n_samples - kept_e),
        actual_trim_pad_head_samp=max(0, det_s - kept_s),
        actual_trim_pad_tail_samp=max(0, kept_e - det_e),
        spans_frames=tuple(spans),
        enter_thresh=enter_thresh,
        exit_thresh=exit_thresh,
        trim_pad_sec=trim_pad_sec,
    )


@dataclass(frozen=True)
class RiskCalibrationResult:
    enter_thresh: float
    exit_thresh: float
    target_max_vocal_loss_rate: float
    achieved_vocal_loss_rate: float
    achieved_contamination_removed_rate: float
    feasible: bool
    evaluated_candidates: int


def calibrate_risk_controlled_thresholds(
    val_p_vocal: Sequence[np.ndarray],
    val_gt_vocal_spans_sec: Sequence[Tuple[float, float]],
    val_durations_sec: Sequence[float],
    *,
    max_vocal_loss_rate: float = 0.01,
    trim_pad_sec: float = 0.06,
    min_speech_frames: int = 2,
    min_gap_frames: int = 15,
    enter_grid: Optional[Sequence[float]] = None,
    exit_grid: Optional[Sequence[float]] = None,
) -> RiskCalibrationResult:
    """
    Risk-controlled operating point calibration on an independent validation set:
        max_{(enter, exit)}  ContaminationRemovedRate(enter, exit)
        subject to           VocalLossRate(enter, exit) <= max_vocal_loss_rate

    Where:
      - VocalLossRate = sum(HeadLoss + TailLoss) / sum(gt_vocal_duration)
      - ContaminationRemovedRate = sum(trimmed_nonvocal_head + trimmed_nonvocal_tail)
                                   / sum(gt_nonvocal_edge_duration)
    If no candidate satisfies the risk bound, selects the candidate with the lowest
    VocalLossRate (breaking ties by highest ContaminationRemovedRate) and sets
    feasible=False so callers never mistake an unfeasible bound for a guarantee.
    """
    if not (len(val_p_vocal) == len(val_gt_vocal_spans_sec) == len(val_durations_sec)):
        raise ValueError("Validation sequences must have identical lengths.")
    if len(val_p_vocal) == 0:
        raise ValueError("Validation set cannot be empty.")

    enters = list(enter_grid) if enter_grid is not None else [
        0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80
    ]
    exits = list(exit_grid) if exit_grid is not None else [
        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60
    ]

    ref_sr = 1000  # 1 ms precision for fast deterministic calibration sweep
    best_feasible: Optional[Tuple[float, float, float, float]] = None  # (contam_rem, -vloss, en, ex)
    best_fallback: Optional[Tuple[float, float, float, float]] = None  # (-vloss, contam_rem, en, ex)
    n_cands = 0

    for en in enters:
        for ex in exits:
            if ex > en:
                continue
            n_cands += 1
            tot_vocal = 0.0
            tot_vloss = 0.0
            tot_edge_nonvocal = 0.0
            tot_edge_removed = 0.0

            for probs, (gt_s, gt_e), dur in zip(
                val_p_vocal, val_gt_vocal_spans_sec, val_durations_sec
            ):
                n_samp = max(1, int(round(dur * ref_sr)))
                dec = decode_vocal_boundaries(
                    probs,
                    sr=ref_sr,
                    n_samples=n_samp,
                    enter_thresh=en,
                    exit_thresh=ex,
                    min_speech_frames=min_speech_frames,
                    min_gap_frames=min_gap_frames,
                    trim_pad_sec=trim_pad_sec,
                )
                gt_v_dur = max(0.0, gt_e - gt_s)
                tot_vocal += gt_v_dur
                head_nonvocal = max(0.0, gt_s)
                tail_nonvocal = max(0.0, dur - gt_e)
                tot_edge_nonvocal += head_nonvocal + tail_nonvocal

                if not dec.has_vocal:
                    # P0-6 fix: charge 100% vocal loss on missed vocal detection so
                    # calibration strictly matches evaluation (never credit conservative
                    # no-detection fallback with 0% vocal loss!).
                    tot_vloss += gt_v_dur
                    continue

                pred_s = dec.kept_start_samp / float(ref_sr)
                pred_e = dec.kept_end_samp / float(ref_sr)

                head_loss = max(0.0, min(gt_e, pred_s) - gt_s)
                tail_loss = max(0.0, gt_e - max(gt_s, pred_e))
                tot_vloss += min(gt_v_dur, head_loss + tail_loss)
                tot_edge_removed += min(head_nonvocal, pred_s) + min(tail_nonvocal, max(0.0, dur - pred_e))

            vloss_rate = tot_vloss / max(tot_vocal, 1e-9)
            contam_rem = tot_edge_removed / max(tot_edge_nonvocal, 1e-9)

            fb_key = (-vloss_rate, contam_rem, en, ex)
            if best_fallback is None or fb_key > best_fallback:
                best_fallback = fb_key

            if vloss_rate <= max_vocal_loss_rate:
                f_key = (contam_rem, -vloss_rate, en, ex)
                if best_feasible is None or f_key > best_feasible:
                    best_feasible = f_key

    if best_feasible is not None:
        contam_rem, neg_vloss, en, ex = best_feasible
        return RiskCalibrationResult(
            enter_thresh=float(en),
            exit_thresh=float(ex),
            target_max_vocal_loss_rate=float(max_vocal_loss_rate),
            achieved_vocal_loss_rate=float(-neg_vloss),
            achieved_contamination_removed_rate=float(contam_rem),
            feasible=True,
            evaluated_candidates=n_cands,
        )

    assert best_fallback is not None
    neg_vloss, contam_rem, en, ex = best_fallback
    return RiskCalibrationResult(
        enter_thresh=float(en),
        exit_thresh=float(ex),
        target_max_vocal_loss_rate=float(max_vocal_loss_rate),
        achieved_vocal_loss_rate=float(-neg_vloss),
        achieved_contamination_removed_rate=float(contam_rem),
        feasible=False,
        evaluated_candidates=n_cands,
    )
