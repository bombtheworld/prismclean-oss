"""
Baseline & Pilot Model Evaluator across Suites E1, E2, and E3 for FrameGuard v2.0.

Evaluates cleanly on canonical 50 Hz physical timestamps:
  - B1: PrismClean v1.1 DSP (pure-NumPy frame analyzer + feature guardrails)
  - B2: Silero VAD (stock 16 kHz 512-sample = 32 ms windows mapped by physical
        timestamps to canonical 50 Hz bins — vocal activity & trimming ONLY)
  - B5: PhysicsOnlyCNN
  - B7: Frozen Mono WavLM (`wavlm_only`)
  - B8: Dual-Stream FrameGuard (`dual_stream` and Ablations B/C/D)

And evaluates the Pilot Go/No-Go Gate criteria automatically:
  1. Dual-Stream vs Mono WavLM improvement on E1/E3 (+3.0 pp target)
  2. Weak-consonant / vocal loss safety vs PrismClean v1.1 DSP
  3. Clean singing false-positive rate on untouched VocalSet (E2)
  4. Bandwidth-balanced control stability on E1
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import json
import math
from pathlib import Path
import numpy as np

from prismclean.adapters.audio import analyze_vocal_frames
from prismclean.frameguard.boundaries import calibrate_risk_controlled_thresholds
from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    TARGET_NAMES,
    WAVLM_SR,
    canonical_num_frames,
    select_robust_mono_channel,
)
from prismclean.frameguard.features import extract_physics_features, linear_resample_stereo
from training.frameguard.metrics import (
    evaluate_boundary_preservation,
    evaluate_multitask_frames,
    paired_cluster_bootstrap_diff,
)


def predict_v1_1_dsp_50hz(stereo: np.ndarray, sr: int) -> np.ndarray:
    """
    Frame-level DSP proxy (`v1_1_frame_dsp_proxy`) mapping PrismClean v1.1 frame
    rules onto canonical 50 Hz [T, 5] pseudo-probabilities.

    Note: Pads mono by 15 ms on each side before calling `analyze_vocal_frames`
    (win=50 ms, hop=20 ms) so frame i covers [20i-15, 20i+35) ms, eliminating
    the 15 ms center offset relative to canonical bin center 20i + 10 ms.
    """
    T = canonical_num_frames(len(stereo), sr)
    if T == 0:
        return np.zeros((0, len(TARGET_NAMES)), dtype=np.float32)

    feats = extract_physics_features(stereo, sr, num_frames=T, normalized=False)
    # 0: vocal_activity via center-aligned v1.1 analyze_vocal_frames (15ms pad for 50ms win / 20ms hop)
    mono = select_robust_mono_channel(stereo).mono
    pad15 = int(round(0.015 * sr))
    req_len = (T - 1) * int(round(0.02 * sr)) + int(round(0.05 * sr))
    rpad = max(pad15, req_len - (len(mono) + pad15))
    mono_centered = np.pad(mono, (pad15, rpad), mode="constant")
    info = analyze_vocal_frames(mono_centered, sr, win_sec=0.05, hop_sec=0.02)
    good = info["good_mask"].astype(np.float32)
    p_vocal = np.zeros(T, dtype=np.float32)
    if len(good) > 0:
        n_copy = min(T, len(good))
        p_vocal[:n_copy] = good[:n_copy]

    # 1: clipping (v1.1 checks hard clip > 0.0025; fails on pre-attenuated clipping by design!)
    p_clip = np.clip(feats[:, 8] / 0.005, 0.0, 1.0)
    # 2: additive_noise (v1.1 spectral flatness > 0.35 in 400-4000 Hz)
    p_noise = np.clip((feats[:, 15] - 0.15) / 0.40, 0.0, 1.0)
    # 3: low_frequency_rumble (v1.1 low_mid > 0.48 or sub_120 energy)
    p_rumble = np.clip((feats[:, 10] + feats[:, 11] - 0.25) / 0.45, 0.0, 1.0)
    # 4: interference (v1.1 stereo width: lr_corr < 0.42 & side/mid > 0.58)
    side_mid_lin = 10.0 ** np.clip(feats[:, 3], -4.0, 2.0)
    p_inter = np.where(
        (feats[:, 5] > 0.5) & (feats[:, 4] < 0.42),
        np.clip((side_mid_lin - 0.30) / 0.60, 0.0, 1.0),
        0.0,
    )

    return np.stack([p_vocal, p_clip, p_noise, p_rumble, p_inter], axis=1).astype(np.float32)


def predict_silero_vad_50hz(stereo: np.ndarray, sr: int, silero_model=None) -> np.ndarray:
    """
    Run official Silero VAD (16 kHz, 512-sample = 32 ms chunks) and map chunk
    probabilities by exact physical timestamps onto canonical 20 ms (50 Hz) bins.
    Returns [T] float32 vocal probabilities (Silero predicts activity only).
    """
    import torch

    T = canonical_num_frames(len(stereo), sr)
    if T == 0:
        return np.zeros(0, dtype=np.float32)

    if silero_model is None:
        from silero_vad import load_silero_vad
        silero_model = load_silero_vad()

    mono = select_robust_mono_channel(stereo).mono
    mono_16k = linear_resample_stereo(mono, sr, WAVLM_SR)[:, 0]
    chunk_size = 512  # 32 ms at 16 kHz (official Silero 16 kHz chunk contract)
    n_chunks = max(1, int(math.ceil(len(mono_16k) / float(chunk_size))))
    padded = np.pad(mono_16k, (0, n_chunks * chunk_size - len(mono_16k)), mode="constant")

    if hasattr(silero_model, "reset_states"):
        silero_model.reset_states()

    chunk_probs = np.zeros(n_chunks, dtype=np.float32)
    with torch.no_grad():
        for ci in range(n_chunks):
            chunk = torch.from_numpy(padded[ci * chunk_size : (ci + 1) * chunk_size]).unsqueeze(0)
            chunk_probs[ci] = float(silero_model(chunk, WAVLM_SR).item())

    # Map physical center timestamps of 20 ms canonical bins to overlapping 32 ms Silero chunks
    out = np.zeros(T, dtype=np.float32)
    for fi in range(T):
        t_center_sec = (fi + 0.5) / float(CANONICAL_FPS)
        c_idx = int(t_center_sec * WAVLM_SR) // chunk_size
        c_idx = max(0, min(n_chunks - 1, c_idx))
        out[fi] = chunk_probs[c_idx]
    return out


def predict_neural_50hz(
    model,
    stereo: np.ndarray,
    sr: int,
    device: str = "cuda",
    chunk_sec: float = 8.0,
    overlap_sec: float = 1.0,
) -> np.ndarray:
    """
    Overlap-add sliding-window inference for arbitrary-length recordings using the
    exact canonical 50 Hz dual-stream contract (zero chunk-seam drift).
    """
    import torch
    from training.frameguard.models import prepare_dual_stream_inputs

    T = canonical_num_frames(len(stereo), sr)
    if T == 0:
        return np.zeros((0, len(TARGET_NAMES)), dtype=np.float32)

    chunk_frames = int(round(chunk_sec * CANONICAL_FPS))
    ov_frames = int(round(overlap_sec * CANONICAL_FPS))
    step_frames = max(1, chunk_frames - ov_frames)

    prep = prepare_dual_stream_inputs(stereo, sr, num_frames=T)
    wav16 = prep["wav16_padded"]
    phys = prep["physics"]

    model.eval()
    acc = np.zeros((T, len(TARGET_NAMES)), dtype=np.float64)
    wsum = np.zeros((T, 1), dtype=np.float64)

    starts = list(range(0, max(1, T - chunk_frames + 1), step_frames))
    if starts[-1] + chunk_frames < T:
        starts.append(max(0, T - chunk_frames))

    with torch.no_grad():
        for sf in starts:
            ef = min(T, sf + chunk_frames)
            sub_len = ef - sf
            w_s = sf * 320
            w_e = w_s + (sub_len - 1) * 320 + 400
            w_sub = wav16[w_s:w_e]
            if len(w_sub) < (sub_len - 1) * 320 + 400:
                w_sub = np.pad(w_sub, (0, (sub_len - 1) * 320 + 400 - len(w_sub)), mode="constant")
            p_sub = phys[sf:ef]

            wt = torch.from_numpy(w_sub).unsqueeze(0).to(device)
            pt = torch.from_numpy(p_sub).unsqueeze(0).to(device)
            logits = model(wt, pt)[0]
            probs = torch.sigmoid(logits.float()).cpu().numpy()

            # Triangular feather weight across overlap margins for seamless boundaries
            w_win = np.ones((sub_len, 1), dtype=np.float64)
            if len(starts) > 1 and ov_frames > 0:
                ramp = np.linspace(0.2, 1.0, min(ov_frames, sub_len // 2))
                if sf > 0 and len(ramp) > 0:
                    w_win[: len(ramp), 0] *= ramp
                if ef < T and len(ramp) > 0:
                    w_win[-len(ramp) :, 0] *= ramp[::-1]

            acc[sf:ef] += probs * w_win
            wsum[sf:ef] += w_win

    return (acc / np.maximum(wsum, 1e-9)).astype(np.float32)


def evaluate_pilot_go_nogo(
    mono_wavlm_e3_f1: Optional[float],
    dual_stream_e3_f1: Optional[float],
    v1_1_vocal_loss_rate: Optional[float],
    dual_stream_vocal_loss_rate: Optional[float],
    vocalset_e2_clean_fp_rate: Optional[float],
    e1_fullband_f1: Optional[float],
    e1_bw_balanced_f1: Optional[float],
    *,
    e2_complete: bool = True,
    e3_complete: bool = True,
    val_calibration_feasible: bool = True,
    e3_positive_frames: int = 100,
    min_e3_positive_frames: int = 50,
) -> Dict[str, Any]:
    """
    Fail-closed quantitative Step 3 Pilot Go/No-Go Gate.

    P0-5 invariant: missing suites (E2 or E3), non-finite metrics, insufficient
    E3 positive support, or infeasible risk calibration MUST return
    `HOLD_INCOMPLETE` rather than silently falling back to synthetic metrics.
    """
    required_vals = (
        mono_wavlm_e3_f1,
        dual_stream_e3_f1,
        v1_1_vocal_loss_rate,
        dual_stream_vocal_loss_rate,
        vocalset_e2_clean_fp_rate,
        e1_fullband_f1,
        e1_bw_balanced_f1,
    )
    all_finite = all(v is not None and math.isfinite(float(v)) for v in required_vals)
    completeness_checks = {
        "e2_suite_complete": bool(e2_complete),
        "e3_suite_complete": bool(e3_complete),
        "e3_sufficient_positives": bool(e3_positive_frames >= min_e3_positive_frames),
        "val_risk_calibration_feasible": bool(val_calibration_feasible),
        "all_metrics_finite": bool(all_finite),
    }
    if not all(completeness_checks.values()):
        return {
            "verdict": "HOLD_INCOMPLETE",
            "completeness": completeness_checks,
            "checks": {},
            "metrics": {
                "e3_positive_frames": int(e3_positive_frames),
            },
        }

    assert mono_wavlm_e3_f1 is not None and dual_stream_e3_f1 is not None
    assert v1_1_vocal_loss_rate is not None and dual_stream_vocal_loss_rate is not None
    assert vocalset_e2_clean_fp_rate is not None
    assert e1_fullband_f1 is not None and e1_bw_balanced_f1 is not None

    gain_pp = (float(dual_stream_e3_f1) - float(mono_wavlm_e3_f1)) * 100.0
    bw_drop_pp = (float(e1_fullband_f1) - float(e1_bw_balanced_f1)) * 100.0

    checks = {
        "dual_beats_mono_by_3pp_on_e3": bool(gain_pp >= 3.0),
        "no_material_vocal_loss_increase_vs_v1_1": bool(
            float(dual_stream_vocal_loss_rate) <= (float(v1_1_vocal_loss_rate) + 0.005)
        ),
        "vocalset_clean_fp_under_15pct": bool(float(vocalset_e2_clean_fp_rate) <= 0.15),
        "bw_balanced_drop_under_5pp": bool(bw_drop_pp <= 5.0),
    }
    return {
        "verdict": "GO_SCALE_STEP4" if all(checks.values()) else "HOLD_INVESTIGATE",
        "completeness": completeness_checks,
        "checks": checks,
        "metrics": {
            "dual_minus_mono_e3_pp": round(gain_pp, 2),
            "v1_1_vocal_loss_rate": round(float(v1_1_vocal_loss_rate), 5),
            "dual_stream_vocal_loss_rate": round(float(dual_stream_vocal_loss_rate), 5),
            "vocalset_e2_clean_fp_rate": round(float(vocalset_e2_clean_fp_rate), 4),
            "bw_balanced_drop_pp": round(bw_drop_pp, 2),
            "e3_positive_frames": int(e3_positive_frames),
        },
    }
