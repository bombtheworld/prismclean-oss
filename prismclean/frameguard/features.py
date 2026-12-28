"""
Pure-NumPy 50 Hz Stereo & Full-Band (24 kHz) Physics Feature Extractor for FrameGuard v2.0.

Design properties:
1. Exact alignment with canonical 50 Hz bins [20i, 20(i+1)) ms (center 20i + 10 ms),
   guaranteeing output shape [T, 18] where T = canonical_num_frames(N_src, sr_src).
2. Waveform clipping & flat-top plateau features are computed on the NATIVE decoded
   waveform BEFORE resampling or normalization so sinc resampling cannot hide
   historical pre-attenuated flat-top clipping.
3. Low-frequency features (<120 Hz and 120-300 Hz) use a centered 100 ms (2400-sample
   at 24 kHz) contextual window so 40-100 Hz rumble spans multiple cycles.
4. Anti-aliasing band-limited FFT resampling handles 16k / 24k / 44.1k / 48k inputs
   without folding >12 kHz energy into the 8-12 kHz band or inventing fake >8 kHz
   content when upsampling 16 kHz inputs.
5. Cleanly partitioned feature indices support Ablations A/B/C/D/E (mono-only,
   +stereo, +highband, full dual-stream).
"""

from __future__ import annotations

from typing import Dict, Tuple
import math
import numpy as np

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    PHYSICS_HOP,
    PHYSICS_LOWFREQ_WIN,
    PHYSICS_SR,
    PHYSICS_WIN,
    canonical_num_frames,
    physics_padding_for_frames,
)


PHYSICS_FEATURE_NAMES: Tuple[str, ...] = (
    "mid_rms_db",               # 0  - 25 ms Mid RMS (dBFS, [-90, 0])
    "max_ch_rms_db",            # 1  - 25 ms max(L_rms, R_rms) (dBFS, anti-phase safe)
    "side_rms_db",              # 2  - 25 ms Side RMS (dBFS, [-90, 0])
    "log_side_mid_ratio",       # 3  - log10((side_rms + 1e-6)/(mid_rms + 1e-6)), [-4, 4]
    "lr_corr",                  # 4  - energy-gated 25 ms L/R Pearson corr, [-1, 1]
    "lr_corr_valid",            # 5  - 1.0 if both L & R active above noise floor, else 0.0
    "peak_abs",                 # 6  - native pre-resample bin max(|L|, |R|), [0, 1]
    "crest_db",                 # 7  - native bin 20*log10(peak / (max_ch_rms + 1e-6)), [0, 30]
    "clip_hard_frac",           # 8  - native pre-resample frac(|x| >= 0.995)
    "flat_top_plateau_frac",    # 9  - native pre-resample historical flat-top clipping frac
    "sub_120_ratio",            # 10 - 100 ms context window energy ratio (<120 Hz)
    "low_mid_120_300_ratio",    # 11 - 100 ms context window energy ratio (120-300 Hz)
    "vocal_core_300_4k_ratio",  # 12 - 25 ms energy ratio (300-4000 Hz)
    "high_air_4k_8k_ratio",     # 13 - 25 ms energy ratio (4000-8000 Hz)
    "upper_band_8k_12k_ratio",  # 14 - 25 ms energy ratio (8000-12000 Hz)
    "spectral_flatness_400_4k", # 15 - 25 ms energy-gated flatness (400-4000 Hz)
    "spectral_flux",            # 16 - frame-to-frame L2 change of normalized 25 ms magnitude spectrum
    "effective_bw_norm",        # 17 - 95% cumulative spectral energy frequency / 12000 Hz
)

PHYSICS_FEATURE_DIM = len(PHYSICS_FEATURE_NAMES)

# Deterministic scaling parameters (center, scale) for stable neural ingestion
# while preserving transparent physical units in extract_physics_features().
PHYSICS_NORM_CENTER = np.array(
    [
        -35.0,  # mid_rms_db
        -35.0,  # max_ch_rms_db
        -50.0,  # side_rms_db
        -1.0,   # log_side_mid_ratio
        0.5,    # lr_corr
        0.5,    # lr_corr_valid
        0.3,    # peak_abs
        12.0,   # crest_db
        0.0,    # clip_hard_frac
        0.0,    # flat_top_plateau_frac
        0.05,   # sub_120_ratio
        0.15,   # low_mid_120_300_ratio
        0.65,   # vocal_core_300_4k_ratio
        0.10,   # high_air_4k_8k_ratio
        0.02,   # upper_band_8k_12k_ratio
        0.10,   # spectral_flatness_400_4k
        0.20,   # spectral_flux
        0.50,   # effective_bw_norm
    ],
    dtype=np.float32,
)

PHYSICS_NORM_SCALE = np.array(
    [
        25.0,   # mid_rms_db
        25.0,   # max_ch_rms_db
        25.0,   # side_rms_db
        1.5,    # log_side_mid_ratio
        0.5,    # lr_corr
        0.5,    # lr_corr_valid
        0.3,    # peak_abs
        6.0,    # crest_db
        0.05,   # clip_hard_frac
        0.05,   # flat_top_plateau_frac
        0.15,   # sub_120_ratio
        0.20,   # low_mid_120_300_ratio
        0.25,   # vocal_core_300_4k_ratio
        0.15,   # high_air_4k_8k_ratio
        0.05,   # upper_band_8k_12k_ratio
        0.15,   # spectral_flatness_400_4k
        0.25,   # spectral_flux
        0.30,   # effective_bw_norm
    ],
    dtype=np.float32,
)

# Clean ablation partitions (Ablations A/B/C/D/E)
MONO_PHYSICS_INDICES: Tuple[int, ...] = (0, 1, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16)
STEREO_PHYSICS_INDICES: Tuple[int, ...] = (2, 3, 4, 5)
HIGHBAND_PHYSICS_INDICES: Tuple[int, ...] = (14, 17)

PHYSICS_ABLATION_GROUPS: Dict[str, Tuple[int, ...]] = {
    "mono_physics": MONO_PHYSICS_INDICES,
    "mono_plus_stereo": tuple(sorted(MONO_PHYSICS_INDICES + STEREO_PHYSICS_INDICES)),
    "mono_plus_highband": tuple(sorted(MONO_PHYSICS_INDICES + HIGHBAND_PHYSICS_INDICES)),
    "full": tuple(range(PHYSICS_FEATURE_DIM)),
}


def normalize_physics_features(feats: np.ndarray) -> np.ndarray:
    """Apply deterministic physical standardization (clipped to [-8, 8] for numerical safety)."""
    x = (np.asarray(feats, dtype=np.float32) - PHYSICS_NORM_CENTER) / PHYSICS_NORM_SCALE
    return np.clip(x, -8.0, 8.0).astype(np.float32)


def _as_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return np.repeat(arr, 2, axis=1)
        if arr.shape[1] >= 2:
            return np.ascontiguousarray(arr[:, :2], dtype=np.float32)
    raise ValueError(f"Expected 1D mono or 2D [N, C] audio array, got shape {arr.shape}")


def linear_resample_stereo(
    stereo: np.ndarray,
    src_sr: int,
    dst_sr: int,
    target_len: int | None = None,
) -> np.ndarray:
    """
    Pure-NumPy band-limited FFT resampler for [N, 2] stereo float32 audio.
    Uses edge-padded rfft/irfft so downsampling prevents >Nyquist aliasing and
    upsampling introduces zero fake high-frequency images.
    """
    arr = _as_stereo_float32(stereo)
    n_in = len(arr)
    if n_in == 0:
        out_len = 0 if target_len is None else max(0, int(target_len))
        return np.zeros((out_len, 2), dtype=np.float32)

    out_len = int(round(n_in * dst_sr / src_sr)) if target_len is None else int(target_len)
    if out_len <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if src_sr == dst_sr and out_len == n_in:
        return arr.copy()

    # Edge-pad before FFT resampling to eliminate circular wrap-around artifacts.
    pad_in = min(max(64, int(round(0.01 * src_sr))), n_in)
    padded = np.pad(arr.astype(np.float64), ((pad_in, pad_in), (0, 0)), mode="edge")
    n_pad_in = padded.shape[0]
    pad_out = int(round(pad_in * dst_sr / src_sr))
    n_pad_out = out_len + 2 * pad_out

    spec = np.fft.rfft(padded, axis=0)
    n_bins_out = n_pad_out // 2 + 1
    out_spec = np.zeros((n_bins_out, 2), dtype=np.complex128)
    copy_bins = min(spec.shape[0], n_bins_out)
    out_spec[:copy_bins] = spec[:copy_bins]
    # Exact Nyquist-bin handling matching scipy.signal.resample for even-length FFTs
    if n_pad_in % 2 == 0 and n_pad_out > n_pad_in:
        # Upsampling from even length: split original Nyquist bin across positive/negative frequencies
        out_spec[spec.shape[0] - 1] *= 0.5
    elif n_pad_out % 2 == 0 and n_pad_out < n_pad_in:
        # Downsampling to even length: double the truncated real Nyquist bin
        out_spec[-1] = out_spec[-1].real * 2.0

    resampled = np.fft.irfft(out_spec, n=n_pad_out, axis=0) * (float(n_pad_out) / float(n_pad_in))
    sliced = resampled[pad_out : pad_out + out_len]
    if len(sliced) < out_len:
        sliced = np.pad(sliced, ((0, out_len - len(sliced)), (0, 0)), mode="edge")
    return sliced.astype(np.float32)


def _compute_native_waveform_bin_features(
    stereo: np.ndarray,
    sr: int,
    num_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (peak_abs, crest_db, clip_hard_frac, flat_top_plateau_frac) directly
    on the native decoded stereo waveform [N, 2] BEFORE any resampling/normalization.
    Mapped to canonical 50 Hz bins [20i, 20(i+1)) ms via exact integer bounds.
    """
    n = len(stereo)
    peak_abs = np.zeros(num_frames, dtype=np.float64)
    crest_db = np.zeros(num_frames, dtype=np.float64)
    clip_hard_frac = np.zeros(num_frames, dtype=np.float64)
    flat_top_frac = np.zeros(num_frames, dtype=np.float64)

    if n == 0 or num_frames == 0:
        return peak_abs, crest_db, clip_hard_frac, flat_top_frac

    # Minimum run length (~0.18 ms) to separate true digital flat-top clipping from
    # smooth low-frequency sine crests (e.g., 80 Hz bass singing at 48 kHz).
    min_run = max(3, int(round(0.00018 * sr)))
    # Require >= (min_run - 1) consecutive near-zero first differences at near-peak amplitude.
    min_diffs = min_run - 1

    L = stereo[:, 0].astype(np.float64)
    R = stereo[:, 1].astype(np.float64)
    abs_L = np.abs(L)
    abs_R = np.abs(R)
    diff_L = np.abs(np.diff(L, prepend=L[0]))
    diff_R = np.abs(np.diff(R, prepend=R[0]))
    if n > 0:
        diff_L[0] = 1.0
        diff_R[0] = 1.0

    # Fast exact bin edges via integer arithmetic: (i * sr) // 50
    idx = np.arange(num_frames + 1, dtype=np.int64)
    edges = np.minimum(n, (idx * int(sr)) // CANONICAL_FPS)

    for i in range(num_frames):
        s = int(edges[i])
        e = int(edges[i + 1])
        if e <= s:
            continue
        seg_abs_l = abs_L[s:e]
        seg_abs_r = abs_R[s:e]
        p_l = float(np.max(seg_abs_l))
        p_r = float(np.max(seg_abs_r))
        p = max(p_l, p_r)
        peak_abs[i] = min(p, 1.5)

        rms_l = math.sqrt(float(np.mean(seg_abs_l * seg_abs_l)))
        rms_r = math.sqrt(float(np.mean(seg_abs_r * seg_abs_r)))
        max_rms = max(rms_l, rms_r)
        if max_rms > 1e-6:
            crest_db[i] = float(np.clip(20.0 * math.log10((p + 1e-9) / (max_rms + 1e-9)), 0.0, 30.0))
        else:
            crest_db[i] = 0.0

        m = e - s
        hard_l = float(np.sum(seg_abs_l >= 0.995))
        hard_r = float(np.sum(seg_abs_r >= 0.995))
        clip_hard_frac[i] = max(hard_l, hard_r) / float(m)

        # Pre-attenuated historical flat-top clipping detector per channel
        best_flat = 0.0
        for ch_abs, ch_diff, ch_peak in ((seg_abs_l, diff_L[s:e], p_l), (seg_abs_r, diff_R[s:e], p_r)):
            if ch_peak < 0.03 or m < min_run:
                continue
            # Samples near local rail with near-zero slope
            near_rail = ch_abs >= (0.985 * ch_peak)
            flat_step = near_rail & (ch_diff <= (2.5e-4 * ch_peak))
            # Check consecutive runs of length >= min_diffs in flat_step (implies >= min_run flat samples)
            if not np.any(flat_step):
                continue
            # Vectorized sliding-window sum for run detection
            csum = np.empty(m + 1, dtype=np.int32)
            csum[0] = 0
            np.cumsum(flat_step.astype(np.int32), out=csum[1:])
            run_ends = (csum[min_diffs:] - csum[:-min_diffs]) == min_diffs
            if np.any(run_ends):
                # Mark all samples belonging to qualifying flat-top runs
                marked = np.zeros(m, dtype=bool)
                end_positions = np.flatnonzero(run_ends)
                for pos in end_positions:
                    # flat_step[pos : pos + min_diffs] true -> samples [max(0, pos-1) : pos + min_diffs]
                    start_k = max(0, int(pos) - 1)
                    end_k = min(m, int(pos) + min_diffs)
                    marked[start_k:end_k] = True
                frac = float(np.mean(marked))
                if frac > best_flat:
                    best_flat = frac
        flat_top_frac[i] = best_flat

    return peak_abs, crest_db, clip_hard_frac, flat_top_frac


def _frame_strided(x: np.ndarray, win: int, hop: int, num_frames: int) -> np.ndarray:
    """Pad x cleanly and return strided view [num_frames, win] centered at (i + 0.5) * hop."""
    left_pad, right_pad = physics_padding_for_frames(len(x), num_frames, win=win, hop=hop)
    xp = np.pad(x.astype(np.float64, copy=False), (left_pad, right_pad), mode="constant")
    stride = xp.strides[0]
    return np.lib.stride_tricks.as_strided(
        xp, shape=(num_frames, win), strides=(hop * stride, stride)
    )


def extract_physics_features(
    audio: np.ndarray,
    sr: int,
    *,
    num_frames: int | None = None,
    normalized: bool = False,
) -> np.ndarray:
    """
    Extract exact 50 Hz 18-D stereo & full-band physics features [T, 18] (float32).

    Args:
        audio: 1D mono [N] or 2D stereo [N, 2] waveform in [-1, 1].
        sr: Native integer sample rate of `audio` (e.g. 16000, 24000, 44100, 48000).
        num_frames: Optional explicit canonical frame count; defaults to
            canonical_num_frames(len(audio), sr).
        normalized: If True, apply deterministic standardization via
            normalize_physics_features().

    Returns:
        Float32 array of shape [T, 18] with guaranteed finite values.
    """
    stereo_native = _as_stereo_float32(audio)
    n_native = len(stereo_native)
    T = canonical_num_frames(n_native, sr) if num_frames is None else int(num_frames)
    if T == 0:
        return np.zeros((0, PHYSICS_FEATURE_DIM), dtype=np.float32)

    # 1. Native pre-resample waveform clipping & crest features
    peak_abs, crest_db, clip_hard_frac, flat_top_frac = _compute_native_waveform_bin_features(
        stereo_native, sr, T
    )

    # 2. Band-limited resample to PHYSICS_SR (24 kHz) for aligned spectral/stereo analysis
    max_24k = (T - 1) * PHYSICS_HOP + PHYSICS_WIN - (PHYSICS_WIN - PHYSICS_HOP) // 2
    target_24k = min(max_24k, max(1, int(round(n_native * PHYSICS_SR / sr))))
    stereo_24k = linear_resample_stereo(stereo_native, sr, PHYSICS_SR, target_len=target_24k)

    L24 = stereo_24k[:, 0].astype(np.float64)
    R24 = stereo_24k[:, 1].astype(np.float64)
    mid24 = 0.5 * (L24 + R24)
    side24 = 0.5 * (L24 - R24)

    # 3. Centered 25 ms frames (win=600, hop=480, left_pad=60)
    Lf = _frame_strided(L24, PHYSICS_WIN, PHYSICS_HOP, T)
    Rf = _frame_strided(R24, PHYSICS_WIN, PHYSICS_HOP, T)
    Mf = _frame_strided(mid24, PHYSICS_WIN, PHYSICS_HOP, T)
    Sf = _frame_strided(side24, PHYSICS_WIN, PHYSICS_HOP, T)

    l_rms = np.sqrt(np.mean(Lf * Lf, axis=1))
    r_rms = np.sqrt(np.mean(Rf * Rf, axis=1))
    mid_rms = np.sqrt(np.mean(Mf * Mf, axis=1))
    side_rms = np.sqrt(np.mean(Sf * Sf, axis=1))
    max_ch_rms = np.maximum(l_rms, r_rms)

    mid_rms_db = np.clip(20.0 * np.log10(mid_rms + 1e-9), -90.0, 0.0)
    max_ch_rms_db = np.clip(20.0 * np.log10(max_ch_rms + 1e-9), -90.0, 0.0)
    side_rms_db = np.clip(20.0 * np.log10(side_rms + 1e-9), -90.0, 0.0)
    log_side_mid = np.clip(np.log10((side_rms + 1e-6) / (mid_rms + 1e-6)), -4.0, 4.0)

    # Energy-gated L/R correlation with explicit validity indicator
    L_centered = Lf - np.mean(Lf, axis=1, keepdims=True)
    R_centered = Rf - np.mean(Rf, axis=1, keepdims=True)
    l_std = np.sqrt(np.mean(L_centered * L_centered, axis=1))
    r_std = np.sqrt(np.mean(R_centered * R_centered, axis=1))
    corr_valid = (l_std > 5e-4) & (r_std > 5e-4)
    denom = np.where(corr_valid, l_std * r_std, 1.0)
    cov = np.mean(L_centered * R_centered, axis=1)
    lr_corr = np.where(corr_valid, np.clip(cov / denom, -1.0, 1.0), 0.0)
    lr_corr_valid = corr_valid.astype(np.float64)

    # 4. Choose anti-phase-safe spectral signal per frame (if Mid cancelled severely,
    #    use stronger L/R channel for spectral distribution while preserving stereo features).
    anti_phase_frame = (max_ch_rms > 1e-4) & (mid_rms < 0.25 * max_ch_rms)
    use_left = l_rms >= r_rms
    spec_frames = np.where(
        anti_phase_frame[:, None],
        np.where(use_left[:, None], Lf, Rf),
        Mf,
    )

    hann25 = np.hanning(PHYSICS_WIN)[None, :]
    spec25_mag = np.abs(np.fft.rfft(spec_frames * hann25, axis=1))
    spec25_pow = spec25_mag * spec25_mag
    freqs25 = np.fft.rfftfreq(PHYSICS_WIN, 1.0 / PHYSICS_SR)
    tot_pow25 = np.sum(spec25_pow, axis=1) + 1e-12
    active25 = max_ch_rms_db > -65.0

    vocal_core = np.where(
        active25,
        np.sum(spec25_pow[:, (freqs25 >= 300.0) & (freqs25 < 4000.0)], axis=1) / tot_pow25,
        0.0,
    )
    high_air = np.where(
        active25,
        np.sum(spec25_pow[:, (freqs25 >= 4000.0) & (freqs25 < 8000.0)], axis=1) / tot_pow25,
        0.0,
    )
    upper_band = np.where(
        active25,
        np.sum(spec25_pow[:, (freqs25 >= 8000.0) & (freqs25 <= 12000.0)], axis=1) / tot_pow25,
        0.0,
    )

    # Energy-gated 400-4000 Hz spectral flatness
    vband_mask = (freqs25 >= 400.0) & (freqs25 <= 4000.0)
    vband = spec25_pow[:, vband_mask] + 1e-12
    sf_raw = np.exp(np.mean(np.log(vband), axis=1)) / (np.mean(vband, axis=1) + 1e-12)
    spectral_flatness = np.where(active25, np.clip(sf_raw, 0.0, 1.0), 0.0)

    # Normalized spectral flux (short-term spectral change)
    mag_norm = spec25_mag / (np.linalg.norm(spec25_mag, axis=1, keepdims=True) + 1e-9)
    flux = np.zeros(T, dtype=np.float64)
    if T > 1:
        diff_mag = mag_norm[1:] - mag_norm[:-1]
        flux[1:] = np.sqrt(np.sum(diff_mag * diff_mag, axis=1))
    flux = np.where(active25, np.clip(flux, 0.0, 2.0), 0.0)

    # Effective bandwidth (95% cumulative spectral power rolloff / 12 kHz)
    cum_pow = np.cumsum(spec25_pow, axis=1)
    thresh95 = 0.95 * np.sum(spec25_pow, axis=1, keepdims=True)
    rolloff_idx = np.argmax(cum_pow >= thresh95, axis=1)
    effective_bw_norm = np.where(
        active25,
        np.clip(freqs25[rolloff_idx] / (0.5 * PHYSICS_SR), 0.0, 1.0),
        0.0,
    )

    # 5. Centered 100 ms low-frequency context window (2400 samples at 24 kHz)
    #    Resolves 40-120 Hz rumble cleanly across 4-12 cycles.
    #    Choose anti-phase-safe 1D track for low-frequency context.
    global_mid_rms = float(np.sqrt(np.mean(mid24 * mid24))) if len(mid24) > 0 else 0.0
    global_max_rms = max(
        float(np.sqrt(np.mean(L24 * L24))) if len(L24) > 0 else 0.0,
        float(np.sqrt(np.mean(R24 * R24))) if len(R24) > 0 else 0.0,
    )
    if global_max_rms > 1e-4 and global_mid_rms < 0.25 * global_max_rms:
        lf_track = L24 if np.mean(L24 * L24) >= np.mean(R24 * R24) else R24
    else:
        lf_track = mid24

    lf_frames = _frame_strided(lf_track, PHYSICS_LOWFREQ_WIN, PHYSICS_HOP, T)
    hann100 = np.hanning(PHYSICS_LOWFREQ_WIN)[None, :]
    spec100_pow = np.abs(np.fft.rfft(lf_frames * hann100, axis=1)) ** 2
    freqs100 = np.fft.rfftfreq(PHYSICS_LOWFREQ_WIN, 1.0 / PHYSICS_SR)
    tot_pow100 = np.sum(spec100_pow, axis=1) + 1e-12
    lf_rms_db = 20.0 * np.log10(np.sqrt(np.mean(lf_frames * lf_frames, axis=1)) + 1e-9)
    active100 = lf_rms_db > -65.0

    sub_120 = np.where(
        active100,
        np.sum(spec100_pow[:, (freqs100 >= 20.0) & (freqs100 < 120.0)], axis=1) / tot_pow100,
        0.0,
    )
    low_mid_120_300 = np.where(
        active100,
        np.sum(spec100_pow[:, (freqs100 >= 120.0) & (freqs100 < 300.0)], axis=1) / tot_pow100,
        0.0,
    )

    feats = np.stack(
        [
            mid_rms_db,
            max_ch_rms_db,
            side_rms_db,
            log_side_mid,
            lr_corr,
            lr_corr_valid,
            peak_abs,
            crest_db,
            clip_hard_frac,
            flat_top_frac,
            sub_120,
            low_mid_120_300,
            vocal_core,
            high_air,
            upper_band,
            spectral_flatness,
            flux,
            effective_bw_norm,
        ],
        axis=1,
    ).astype(np.float32)

    # Final numerical safety guard
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if normalized:
        return normalize_physics_features(feats)
    return feats
