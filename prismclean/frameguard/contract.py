"""
Canonical 50 Hz alignment contract and factorized label schema for FrameGuard v2.0.

Key guarantees:
1. Canonical frame bin i covers [20i, 20(i+1)) ms with exact center 20i + 10 ms.
2. Exact integer/rational mapping between canonical 50 Hz frame indices and
   original sample coordinates at any integer sample rate (16k, 24k, 44.1k, 48k)
   with zero accumulated floating-point drift.
3. Exact WavLM-Base+ CNN frontend alignment (RF=400 samples, stride=320 samples
   at 16 kHz -> fixed left_pad=40 samples so frame i centers at 320i + 160 = 20i+10 ms).
4. Factorized output heads: Head A (vocal_activity, used for boundary preservation)
   is strictly separated from Head B (independent defect localizers).
5. Anti-phase Mid-channel cancellation protection: detects R ~= -L cancellation
   and routes the stronger original channel to mono speech encoders while keeping
   full stereo channels for the physics stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np


FRAMEGUARD_SCHEMA_VERSION = "frameguard_v2_pilot_1"

CANONICAL_FPS = 50
CANONICAL_HOP_SEC = 0.02

# WavLM-Base+ CNN feature encoder:
# conv_kernel = [10, 3, 3, 3, 3, 2, 2], conv_stride = [5, 2, 2, 2, 2, 2, 2]
# Total stride S = 320 samples (20ms), receptive field R = 400 samples (25ms).
WAVLM_SR = 16000
WAVLM_CONV_STRIDE = 320
WAVLM_CONV_RF = 400
WAVLM_LEFT_PAD = (WAVLM_CONV_RF - WAVLM_CONV_STRIDE) // 2  # 40 samples = 2.5ms

# Full-band stereo physics stream (24 kHz spectral analysis, 25ms win, 20ms hop)
PHYSICS_SR = 24000
PHYSICS_HOP = 480
PHYSICS_WIN = 600
PHYSICS_LEFT_PAD = (PHYSICS_WIN - PHYSICS_HOP) // 2  # 60 samples = 2.5ms
PHYSICS_LOWFREQ_WIN = 2400  # 100ms context window for <120Hz and 120-300Hz

# Factorized pilot targets:
# Index 0 drives vocal preservation / trimming; indices 1..4 are independent defects.
TARGET_NAMES: Tuple[str, ...] = (
    "vocal_activity",
    "clipping",
    "additive_noise",
    "low_frequency_rumble",
    "interference",
)
VOCAL_ACTIVITY_INDEX = 0
DEFECT_NAMES: Tuple[str, ...] = TARGET_NAMES[1:]
DEFECT_HEAD_INDICES: Tuple[int, ...] = (1, 2, 3, 4)


def canonical_num_frames(n_samples: int, sr: int) -> int:
    """
    Exact number of canonical 20ms (50 Hz) bins covering n_samples at sample rate sr:
        T = ceil(50 * n_samples / sr)
    Returns 0 for empty input.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError(f"n_samples must be a non-negative integer, got {n_samples!r}")
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if n_samples == 0:
        return 0
    return (CANONICAL_FPS * n_samples + sr - 1) // sr


def wavlm_padding_for_frames(n_samples_16k: int, num_frames: int) -> Tuple[int, int]:
    """
    Compute (left_pad, right_pad) at 16 kHz so that WavLM's unpadded CNN frontend
    (RF=400, stride=320) outputs EXACTLY num_frames frames with frame i centered
    at canonical 20i + 10 ms (original sample 320*i + 160).
    """
    if num_frames <= 0:
        return 0, 0
    if n_samples_16k < 0:
        raise ValueError(f"n_samples_16k must be >= 0, got {n_samples_16k!r}")
    required_padded = (num_frames - 1) * WAVLM_CONV_STRIDE + WAVLM_CONV_RF
    left_pad = WAVLM_LEFT_PAD
    right_pad = required_padded - (n_samples_16k + left_pad)
    if right_pad < 0:
        # Caller passed a 16k array longer than num_frames * 320 + 40; caller must trim first.
        raise ValueError(
            f"n_samples_16k={n_samples_16k} exceeds capacity for num_frames={num_frames} "
            f"(max {required_padded - left_pad})."
        )
    return left_pad, right_pad


def physics_padding_for_frames(
    n_samples_sr: int,
    num_frames: int,
    win: int = PHYSICS_WIN,
    hop: int = PHYSICS_HOP,
) -> Tuple[int, int]:
    """
    Compute (left_pad, right_pad) so a sliding window of size `win` and stride `hop`
    outputs EXACTLY num_frames frames with frame i centered at (i + 0.5) * hop.
    """
    if num_frames <= 0:
        return 0, 0
    if win < hop or (win - hop) % 2 != 0:
        raise ValueError(f"win ({win}) must be >= hop ({hop}) with even (win - hop).")
    required_padded = (num_frames - 1) * hop + win
    left_pad = (win - hop) // 2
    right_pad = required_padded - (n_samples_sr + left_pad)
    if right_pad < 0:
        raise ValueError(
            f"n_samples={n_samples_sr} exceeds capacity for num_frames={num_frames} "
            f"(max {required_padded - left_pad})."
        )
    return left_pad, right_pad


def frame_index_to_sample_span(frame_idx: int, sr: int, n_samples: int) -> Tuple[int, int]:
    """
    Exact integer/rational mapping from canonical 50 Hz bin `frame_idx` to
    [start_samp, end_samp) in the original sr waveform (clamped to [0, n_samples]).
    Uses integer floor division (frame_idx * sr) // 50 so boundaries never drift.
    """
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx!r}")
    s = min(n_samples, (frame_idx * sr) // CANONICAL_FPS)
    e = min(n_samples, ((frame_idx + 1) * sr) // CANONICAL_FPS)
    if e < s:
        e = s
    return int(s), int(e)


def frames_to_sample_bounds(
    start_frame: int,
    end_frame_exclusive: int,
    sr: int,
    n_samples: int,
) -> Tuple[int, int]:
    """
    Map half-open canonical frame range [start_frame, end_frame_exclusive)
    to exact integer sample bounds [start_samp, end_samp) in original sr.
    """
    if start_frame < 0 or end_frame_exclusive < start_frame:
        raise ValueError(
            f"Invalid frame span [{start_frame}, {end_frame_exclusive})"
        )
    s = min(n_samples, (start_frame * sr) // CANONICAL_FPS)
    e = min(n_samples, (end_frame_exclusive * sr) // CANONICAL_FPS)
    return int(s), int(max(s, e))


def sample_span_to_frame_slice(
    start_samp: int,
    end_samp: int,
    sr: int,
    num_frames: int,
) -> Tuple[int, int]:
    """
    Map a sample interval [start_samp, end_samp) at sample rate sr to the
    overlapping half-open canonical 50 Hz frame slice [f_start, f_end).
    """
    if num_frames <= 0 or end_samp <= start_samp:
        return 0, 0
    s = max(0, int(start_samp))
    e = max(s, int(end_samp))
    f_start = (s * CANONICAL_FPS) // sr
    f_end = (e * CANONICAL_FPS + sr - 1) // sr
    f_start = max(0, min(num_frames, f_start))
    f_end = max(f_start, min(num_frames, f_end))
    return int(f_start), int(f_end)


@dataclass(frozen=True)
class RobustMonoSelection:
    mono: np.ndarray
    policy: str  # "mid" | "left_anti_phase_fallback" | "right_anti_phase_fallback" | "mono_input"
    mid_cancellation_detected: bool
    mid_rms: float
    side_rms: float
    lr_corr: float


def select_robust_mono_channel(stereo: np.ndarray) -> RobustMonoSelection:
    """
    Produce a safe mono waveform for speech encoders (e.g. WavLM) without falling
    prey to Mid-channel cancellation (R ~= -L -> Mid ~= 0).

    - For 1D mono inputs: returns as-is with policy='mono_input'.
    - For 2D stereo [N, 2]: normally uses Mid = 0.5 * (L + R).
    - If severe Mid cancellation is detected (side_rms > 1.5 * mid_rms AND lr_corr < -0.5,
      or mid_rms < 0.25 * max(L_rms, R_rms) with active channel energy > 1e-4), selects
      the stronger original channel (L or R) while preserving the full stereo waveform
      for the physics stream.
    """
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if len(arr) > 0 else 0.0
        return RobustMonoSelection(
            mono=arr.copy(),
            policy="mono_input",
            mid_cancellation_detected=False,
            mid_rms=rms,
            side_rms=0.0,
            lr_corr=1.0,
        )
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 1D mono or 2D [N, 2] stereo array, got shape {arr.shape}")

    L = arr[:, 0].astype(np.float64)
    R = arr[:, 1].astype(np.float64)
    if len(L) == 0:
        return RobustMonoSelection(
            mono=np.zeros(0, dtype=np.float32),
            policy="mid",
            mid_cancellation_detected=False,
            mid_rms=0.0,
            side_rms=0.0,
            lr_corr=1.0,
        )

    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    side_rms = float(np.sqrt(np.mean(side ** 2)))
    l_rms = float(np.sqrt(np.mean(L ** 2)))
    r_rms = float(np.sqrt(np.mean(R ** 2)))
    max_ch_rms = max(l_rms, r_rms)

    std_l = float(np.std(L))
    std_r = float(np.std(R))
    if std_l > 1e-7 and std_r > 1e-7:
        lr_corr = float(np.clip(np.corrcoef(L, R)[0, 1], -1.0, 1.0))
        if not math.isfinite(lr_corr):
            lr_corr = 0.0
    else:
        lr_corr = 1.0

    severe_cancellation = (max_ch_rms > 1e-4) and (
        (side_rms > 1.5 * (mid_rms + 1e-9) and lr_corr < -0.5)
        or (mid_rms < 0.25 * max_ch_rms)
    )

    if severe_cancellation:
        if l_rms >= r_rms:
            return RobustMonoSelection(
                mono=arr[:, 0].copy(),
                policy="left_anti_phase_fallback",
                mid_cancellation_detected=True,
                mid_rms=mid_rms,
                side_rms=side_rms,
                lr_corr=lr_corr,
            )
        return RobustMonoSelection(
            mono=arr[:, 1].copy(),
            policy="right_anti_phase_fallback",
            mid_cancellation_detected=True,
            mid_rms=mid_rms,
            side_rms=side_rms,
            lr_corr=lr_corr,
        )

    return RobustMonoSelection(
        mono=mid.astype(np.float32),
        policy="mid",
        mid_cancellation_detected=False,
        mid_rms=mid_rms,
        side_rms=side_rms,
        lr_corr=lr_corr,
    )
