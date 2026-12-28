"""
Deterministic, severity-aware corruption & anti-shortcut generator for FrameGuard v2.0.

Key design guarantees:
1. Generates explicit (targets, validity_mask, intervention_mask, severity_mask)
   for all 5 factorized pilot heads:
       [vocal_activity, clipping, additive_noise, low_frequency_rumble, interference]
2. Severity-verified labels (no blind intervention=defect bugs):
   - Clipping marks frames only where actual pre-clipping sample excursions occur
     (including pre-attenuated historical flat-top clipping: clip -> gain reduction!).
   - Clean soft compression / peak limiting hard negatives are labeled clipping=0.
   - Additive noise marks frames only where actual local noise exceeds audible floor
     and local SNR <= threshold (e.g. +35 dB noise is NOT falsely marked defective).
3. Anti-shortcut randomization (independent of defect labels!):
   - Randomizes effective bandwidth (low-passes clean 24 kHz clips to 16 kHz / 12 kHz
     equally alongside corrupted clips so MUSAN 16 kHz bandwidth is NEVER a shortcut).
   - Randomizes mono vs legitimate clean stereo room ambience, loudness, and gentle EQ.
4. Separate held-out `test_unseen` corruption recipes prevent overfitting to the
   training signal generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    PHYSICS_SR,
    TARGET_NAMES,
    canonical_num_frames,
    frame_index_to_sample_span,
    sample_span_to_frame_slice,
)
from prismclean.frameguard.features import linear_resample_stereo
from training.frameguard.silver_labels import SilverActivityLabels, generate_clean_acoustic_activity


@dataclass
class CorruptedSample:
    stereo: np.ndarray              # [N, 2] float32 at sr (default 24 kHz)
    sr: int
    targets: np.ndarray             # [T, 5] float32 in [0, 1]
    validity_mask: np.ndarray       # [T, 5] float32 in {0, 1}
    intervention_mask: np.ndarray   # [T, 5] float32 in {0, 1}
    severity_mask: np.ndarray       # [T, 5] float32 in [0, 1]
    gt_vocal_span_sec: Tuple[float, float]
    metadata: Dict[str, Any]


def _fft_bandpass(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Zero-phase pure-NumPy FFT bandpass/lowpass/highpass filter."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return arr.astype(np.float32)
    spec = np.fft.rfft(arr, axis=0)
    freqs = np.fft.rfftfreq(len(arr), 1.0 / sr)
    mask = np.ones_like(freqs)
    if lo_hz > 0.0:
        mask *= 1.0 / (1.0 + (lo_hz / np.maximum(freqs, 1e-3)) ** 6)
        mask[0] = 0.0
    if hi_hz > 0.0 and hi_hz < 0.5 * sr:
        mask *= 1.0 / (1.0 + (freqs / hi_hz) ** 8)
    if arr.ndim == 2:
        spec *= mask[:, None]
    else:
        spec *= mask
    return np.fft.irfft(spec, n=len(arr), axis=0).astype(np.float32)


def _generate_colored_noise(
    n: int,
    sr: int,
    rng: np.random.Generator,
    kind: str = "pink",
    stereo: bool = False,
) -> np.ndarray:
    """Generate white, pink, brown, or band-limited hiss noise [N, 2]."""
    ch = 2 if stereo else 1
    w = rng.standard_normal((n, ch)).astype(np.float64)
    spec = np.fft.rfft(w, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    if kind == "pink":
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    elif kind == "brown":
        scale = 1.0 / np.maximum(freqs, 20.0)
    elif kind == "hiss_band":
        scale = ((freqs >= 350.0) & (freqs <= 7500.0)).astype(np.float64)
    elif kind == "hf_hiss":
        scale = ((freqs >= 2500.0) & (freqs <= 11500.0)).astype(np.float64)
    else:
        scale = np.ones_like(freqs)
    scale[0] = 0.0
    y = np.fft.irfft(spec * scale[:, None], n=n, axis=0)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    y = (y / rms).astype(np.float32)
    if ch == 1:
        y = np.repeat(y, 2, axis=1)
    return y


def _add_clean_stereo_ambience(
    stereo: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    wet_mix: float = 0.08,
) -> np.ndarray:
    """
    Legitimate clean studio stereo width / subtle room ambience (HARD NEGATIVE:
    NOT a defect!). Decorrelates L/R gently with a short early reflection tail
    (< 35 ms) so clean stereo recordings are never misclassified as stereo bleed.
    """
    n = len(stereo)
    if n < 64:
        return stereo.copy()
    d_l = int(round(rng.uniform(0.004, 0.014) * sr))
    d_r = int(round(rng.uniform(0.007, 0.020) * sr))
    amb_l = np.zeros(n, dtype=np.float32)
    amb_r = np.zeros(n, dtype=np.float32)
    if d_l < n:
        amb_l[d_l:] = stereo[: n - d_l, 0] * 0.7
    if d_r < n:
        amb_r[d_r:] = stereo[: n - d_r, 1] * 0.7
    amb = np.stack([amb_l, amb_r], axis=1)
    amb = _fft_bandpass(amb, sr, 200.0, 6500.0)
    out = (1.0 - wet_mix) * stereo + wet_mix * amb
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def _apply_clean_compression(stereo: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Legitimate clean broadcast vocal compression / gentle limiting (HARD NEGATIVE:
    smooth gain reduction without harsh clipping distortion; clipping target = 0).
    """
    thresh = float(rng.uniform(0.35, 0.55))
    ratio = float(rng.uniform(2.5, 4.0))
    mag = np.abs(stereo)
    over = np.maximum(0.0, mag - thresh)
    gain = np.where(mag > thresh, (thresh + over / ratio) / (mag + 1e-9), 1.0)
    return (stereo * gain).astype(np.float32)


def _fit_clip_to_length(
    audio_2d: np.ndarray,
    target_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Randomly crop or loop an external noise/music/interference clip to target_len."""
    n = len(audio_2d)
    if n == 0 or target_len <= 0:
        return np.zeros((max(0, target_len), 2), dtype=np.float32)
    if n >= target_len:
        start = int(rng.integers(0, n - target_len + 1))
        return audio_2d[start : start + target_len].astype(np.float32, copy=True)
    reps = (target_len + n - 1) // n
    tiled = np.tile(audio_2d, (reps, 1))
    return tiled[:target_len].astype(np.float32, copy=True)


def _frame_rms(stereo: np.ndarray, sr: int, T: int) -> np.ndarray:
    """Max-channel RMS per canonical 50 Hz bin."""
    n = len(stereo)
    out = np.zeros(T, dtype=np.float64)
    for i in range(T):
        s, e = frame_index_to_sample_span(i, sr, n)
        if e > s:
            seg = stereo[s:e].astype(np.float64)
            out[i] = max(
                math.sqrt(float(np.mean(seg[:, 0] ** 2))),
                math.sqrt(float(np.mean(seg[:, 1] ** 2))),
            )
    return out


def synthesize_training_example(
    clean_vocal: np.ndarray,
    sr: int,
    *,
    rng: np.random.Generator,
    silver_activity: Optional[SilverActivityLabels] = None,
    noise_pool: Optional[List[np.ndarray]] = None,
    interference_pool: Optional[List[np.ndarray]] = None,
    recipe_split: str = "train",
    force_clean: bool = False,
    force_bandwidth_hz: Optional[float] = None,
    add_dirty_edges: bool = True,
    target_sr: int = PHYSICS_SR,
) -> CorruptedSample:
    """
    Build one severity-verified, bandwidth-balanced training or evaluation example
    from a clean vocal clip, returning exact 50 Hz frame targets and validity masks.

    Targets order (`TARGET_NAMES`):
      0: vocal_activity
      1: clipping
      2: additive_noise
      3: low_frequency_rumble
      4: interference
    """
    # 1. Standardize clean vocal to stereo at target_sr (24 kHz)
    v_stereo = linear_resample_stereo(clean_vocal, sr, target_sr)
    sr_use = target_sr

    # Peak-normalize clean vocal gently to realistic working level (-22 to -12 dBFS)
    v_rms = float(np.sqrt(np.mean(v_stereo.astype(np.float64) ** 2))) + 1e-9
    base_rms_db = float(rng.uniform(-22.0, -13.0))
    base_gain = min((10.0 ** (base_rms_db / 20.0)) / v_rms, 0.90 / (float(np.max(np.abs(v_stereo))) + 1e-9))
    v_stereo = (v_stereo * base_gain).astype(np.float32)

    # 2. Compute silver vocal activity STRICTLY BEFORE any corruption or edge padding
    if silver_activity is None:
        silver = generate_clean_acoustic_activity(v_stereo, sr_use)
    else:
        silver = silver_activity
    T_v = len(silver.y_vocal)

    # 3. Optional leading/trailing silence/dirty-edge padding with exact frame alignment
    pad_head_frames = 0
    pad_tail_frames = 0
    if add_dirty_edges and rng.random() < 0.70:
        pad_head_frames = int(rng.integers(5, 35))   # 100 ms .. 700 ms
        pad_tail_frames = int(rng.integers(5, 35))
    hop = sr_use // CANONICAL_FPS  # 480 samples at 24 kHz
    pad_head_samp = pad_head_frames * hop
    pad_tail_samp = pad_tail_frames * hop

    n_total = pad_head_samp + len(v_stereo) + pad_tail_samp
    base = np.zeros((n_total, 2), dtype=np.float32)
    base[pad_head_samp : pad_head_samp + len(v_stereo)] = v_stereo
    T = canonical_num_frames(n_total, sr_use)

    targets = np.zeros((T, len(TARGET_NAMES)), dtype=np.float32)
    validity = np.ones((T, len(TARGET_NAMES)), dtype=np.float32)
    interventions = np.zeros((T, len(TARGET_NAMES)), dtype=np.float32)
    severity = np.zeros((T, len(TARGET_NAMES)), dtype=np.float32)

    # Map pre-corruption vocal activity into padded timeline (padding frames are strictly non-vocal)
    v_end_frame = min(T, pad_head_frames + T_v)
    copy_len = max(0, v_end_frame - pad_head_frames)
    if copy_len > 0:
        targets[pad_head_frames:v_end_frame, 0] = silver.y_vocal[:copy_len]
        validity[pad_head_frames:v_end_frame, 0] = silver.m_vocal[:copy_len]

    gt_onset_f = pad_head_frames + silver.onset_frame
    gt_offset_f = min(T, pad_head_frames + silver.offset_frame_exclusive)
    gt_vocal_span_sec = (round(gt_onset_f / float(CANONICAL_FPS), 4), round(gt_offset_f / float(CANONICAL_FPS), 4))

    # Track clean vocal frame RMS for SNR-verified severity checks
    vocal_frame_rms = _frame_rms(base, sr_use, T)

    # 4. Anti-shortcut nuisance randomization applied INDEPENDENTLY of defect labels
    is_clean_example = force_clean or (rng.random() < 0.30)
    applied_ops: List[str] = []

    # Randomize clean stereo ambience / compression hard negatives on BOTH clean and corrupted clips
    stereo_mode = "dual_mono"
    if rng.random() < 0.25:
        base = _add_clean_stereo_ambience(base, sr_use, rng, wet_mix=float(rng.uniform(0.05, 0.14)))
        stereo_mode = "clean_stereo_ambience"
        applied_ops.append("clean_stereo_ambience")
    if rng.random() < 0.20:
        base = _apply_clean_compression(base, rng)
        applied_ops.append("clean_compression")

    # Independent bandwidth control (decorrelates 16 kHz / 8 kHz bandwidth from MUSAN defects!)
    if force_bandwidth_hz is not None:
        bw_hz = float(force_bandwidth_hz)
    else:
        bw_roll = rng.random()
        if bw_roll < 0.30:
            bw_hz = 7600.0   # 16 kHz equivalent effective bandwidth
        elif bw_roll < 0.42:
            bw_hz = 5500.0   # 12 kHz narrowband
        else:
            bw_hz = 12000.0  # full 24 kHz band

    if bw_hz < 11500.0:
        base = _fft_bandpass(base, sr_use, 0.0, bw_hz)
        applied_ops.append(f"bw_{int(bw_hz)}hz")

    y = base.copy()

    def _random_interval(min_frac: float = 0.25, max_frac: float = 1.0) -> Tuple[int, int]:
        if rng.random() < 0.35:
            return 0, n_total
        span_len = max(hop * 4, int(round(n_total * float(rng.uniform(min_frac, max_frac)))))
        span_len = min(span_len, n_total)
        start = int(rng.integers(0, max(1, n_total - span_len + 1)))
        return start, start + span_len

    # 5. Apply controlled defects (when not a clean example)
    if not is_clean_example:
        # Choose 1..2 independent defects to overlay (realistic multi-defect clips!)
        defect_choices = ["clipping", "additive_noise", "low_frequency_rumble", "interference"]
        k_defects = 1 if rng.random() < 0.65 else 2
        chosen = list(rng.choice(defect_choices, size=k_defects, replace=False))

        # --- Defect 2: Additive noise ---
        if "additive_noise" in chosen:
            s_samp, e_samp = _random_interval(0.25, 1.0)
            seg_len = e_samp - s_samp
            use_pool = (noise_pool is not None and len(noise_pool) > 0 and rng.random() < 0.65)
            if use_pool:
                raw_n = noise_pool[int(rng.integers(0, len(noise_pool)))]
                noise_seg = _fit_clip_to_length(raw_n, seg_len, rng)
                noise_src = "pool_noise"
            else:
                if recipe_split == "test_unseen":
                    # Held-out synthetic noise families distinct from train (pink/white/hiss_band)
                    if rng.random() < 0.5:
                        noise_seg = _generate_colored_noise(seg_len, sr_use, rng, kind="hf_hiss", stereo=True)
                        noise_src = "synth_unseen_hf_hiss"
                    else:
                        base_n = _generate_colored_noise(seg_len, sr_use, rng, kind="brown", stereo=True)
                        t_mod = np.arange(seg_len, dtype=np.float64) / float(sr_use)
                        mod = (0.55 + 0.45 * np.sin(2.0 * math.pi * rng.uniform(1.5, 4.5) * t_mod))[:, None]
                        noise_seg = (base_n * mod).astype(np.float32)
                        noise_src = "synth_unseen_mod_colored"
                else:
                    kinds = ("pink", "white", "hiss_band")
                    kind = kinds[int(rng.integers(0, len(kinds)))]
                    noise_seg = _generate_colored_noise(seg_len, sr_use, rng, kind=kind, stereo=(rng.random() < 0.5))
                    noise_src = f"synth_{kind}"

            # Respect clip effective bandwidth so noise doesn't leak bandwidth identity
            if bw_hz < 11500.0:
                noise_seg = _fft_bandpass(noise_seg, sr_use, 0.0, bw_hz)

            # Scale noise relative to active vocal RMS (SNR -2 to +18 dB; occasional +30 dB near-inaudible check)
            active_rms = float(np.median(vocal_frame_rms[vocal_frame_rms > 1e-3])) if np.any(vocal_frame_rms > 1e-3) else 0.08
            snr_db = float(rng.uniform(-2.0, 18.0))
            n_rms = float(np.sqrt(np.mean(noise_seg.astype(np.float64) ** 2))) + 1e-9
            scale = (active_rms * (10.0 ** (-snr_db / 20.0))) / n_rms
            noise_full = np.zeros_like(y)
            noise_full[s_samp:e_samp] = noise_seg * scale
            y = y + noise_full

            f0, f1 = sample_span_to_frame_slice(s_samp, e_samp, sr_use, T)
            interventions[f0:f1, 2] = 1.0
            n_frame_rms = _frame_rms(noise_full, sr_use, T)
            for fi in range(f0, f1):
                nr = n_frame_rms[fi]
                vr = vocal_frame_rms[fi]
                n_db = 20.0 * math.log10(nr + 1e-9)
                local_snr = 20.0 * math.log10((vr + 1e-9) / (nr + 1e-9))
                # Severity-verified: audible noise floor (> -45 dBFS) and perceptible relative to vocal (SNR <= 22 dB)
                if n_db > -45.0 and (vr < 1e-3 or local_snr <= 22.0):
                    sev = float(np.clip((22.0 - min(local_snr, 22.0)) / 24.0 if vr >= 1e-3 else (n_db + 45.0) / 30.0, 0.05, 1.0))
                    targets[fi, 2] = 1.0
                    severity[fi, 2] = sev
            applied_ops.append(f"noise:{noise_src}:snr{snr_db:.1f}dB")

        # --- Defect 3: Low-frequency rumble ---
        if "low_frequency_rumble" in chosen:
            s_samp, e_samp = _random_interval(0.30, 1.0)
            seg_len = e_samp - s_samp
            t_vec = np.arange(seg_len, dtype=np.float64) / float(sr_use)
            if recipe_split == "test_unseen":
                # Held-out recipe: 60 Hz mains hum + 120 Hz harmonic + wind-like modulated sub-bass
                rumble_1d = (
                    0.55 * np.sin(2.0 * math.pi * 60.0 * t_vec + rng.uniform(0, 6.28))
                    + 0.25 * np.sin(2.0 * math.pi * 120.0 * t_vec)
                )
                wind = _generate_colored_noise(seg_len, sr_use, rng, kind="brown")[:, 0]
                wind = _fft_bandpass(wind, sr_use, 20.0, 110.0)
                rumble_1d = rumble_1d + 0.8 * wind
            else:
                raw_r = _generate_colored_noise(seg_len, sr_use, rng, kind="brown")[:, 0]
                rumble_1d = _fft_bandpass(raw_r, sr_use, 22.0, 115.0)
                if rng.random() < 0.5:
                    hum_f = 50.0 if rng.random() < 0.5 else 60.0
                    rumble_1d = rumble_1d + 0.45 * np.sin(2.0 * math.pi * hum_f * t_vec)
            r_rms = float(np.sqrt(np.mean(rumble_1d ** 2))) + 1e-9
            active_rms = float(np.median(vocal_frame_rms[vocal_frame_rms > 1e-3])) if np.any(vocal_frame_rms > 1e-3) else 0.08
            r_target = active_rms * float(rng.uniform(0.35, 1.4))
            rumble_seg = np.repeat((rumble_1d * (r_target / r_rms))[:, None].astype(np.float32), 2, axis=1)
            rumble_full = np.zeros_like(y)
            rumble_full[s_samp:e_samp] = rumble_seg
            y = y + rumble_full

            f0, f1 = sample_span_to_frame_slice(s_samp, e_samp, sr_use, T)
            interventions[f0:f1, 3] = 1.0
            r_frame_rms = _frame_rms(rumble_full, sr_use, T)
            for fi in range(f0, f1):
                rr = r_frame_rms[fi]
                if 20.0 * math.log10(rr + 1e-9) > -42.0:
                    targets[fi, 3] = 1.0
                    severity[fi, 3] = float(np.clip(rr / (vocal_frame_rms[fi] + rr + 1e-6), 0.1, 1.0))
            applied_ops.append("low_freq_rumble")

        # --- Defect 4: Interference (competing voice / music bleed / wide harmony / anti-phase) ---
        if "interference" in chosen:
            s_samp, e_samp = _random_interval(0.25, 1.0)
            seg_len = e_samp - s_samp
            inter_full = np.zeros_like(y)
            active_rms = float(np.median(vocal_frame_rms[vocal_frame_rms > 1e-3])) if np.any(vocal_frame_rms > 1e-3) else 0.08

            mode_roll = rng.random()
            if interference_pool is not None and len(interference_pool) > 0 and mode_roll < 0.70:
                raw_i = interference_pool[int(rng.integers(0, len(interference_pool)))]
                inter_seg = _fit_clip_to_length(raw_i, seg_len, rng)
                # Optionally pan interference stereo-wide or keep centered (hard mono bleed!)
                if rng.random() < 0.55:
                    # Wide stereo / out-of-phase accompaniment bleed
                    inter_seg = np.stack([inter_seg[:, 0], -0.85 * inter_seg[:, 1]], axis=1)
                    stereo_mode = "wide_interference"
                if bw_hz < 11500.0:
                    inter_seg = _fft_bandpass(inter_seg, sr_use, 0.0, bw_hz)
                sir_db = float(rng.uniform(-3.0, 12.0))
                i_rms = float(np.sqrt(np.mean(inter_seg.astype(np.float64) ** 2))) + 1e-9
                inter_seg = inter_seg * ((active_rms * (10.0 ** (-sir_db / 20.0))) / i_rms)
                inter_full[s_samp:e_samp] = inter_seg
                y = y + inter_full
                applied_ops.append(f"interference:pool:sir{sir_db:.1f}dB")
            else:
                # Synthetic interference: distinct held-out recipe for test_unseen
                t_vec = np.arange(seg_len, dtype=np.float64) / float(sr_use)
                if recipe_split == "test_unseen":
                    # Held-out: FM-modulated formant-like interference with inter-channel delay (ITD)
                    f0_hz = float(rng.uniform(140.0, 420.0))
                    phase = 2.0 * math.pi * (f0_hz * t_vec + 8.0 * np.sin(2.0 * math.pi * 4.0 * t_vec))
                    tone = 0.55 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.20 * np.sin(3.0 * phase)
                    c_rms = float(np.sqrt(np.mean(tone ** 2))) + 1e-9
                    sir_db = float(rng.uniform(0.0, 11.0))
                    tone_s = (tone * ((active_rms * (10.0 ** (-sir_db / 20.0))) / c_rms)).astype(np.float32)
                    itd = int(round(rng.uniform(0.0015, 0.004) * sr_use))
                    tone_r = np.zeros_like(tone_s)
                    if itd < seg_len:
                        tone_r[itd:] = -0.85 * tone_s[: seg_len - itd]
                    inter_seg = np.stack([tone_s, tone_r], axis=1)
                    stereo_mode = "unseen_itd_interference"
                    inter_full[s_samp:e_samp] = inter_seg
                    y = y + inter_full
                    applied_ops.append(f"interference:unseen_fm_itd:sir{sir_db:.1f}dB")
                else:
                    f0_hz = float(rng.uniform(160.0, 380.0))
                    chord = (
                        0.5 * np.sin(2.0 * math.pi * f0_hz * t_vec)
                        + 0.35 * np.sin(2.0 * math.pi * (f0_hz * 1.25) * t_vec)
                        + 0.25 * np.sin(2.0 * math.pi * (f0_hz * 1.50) * t_vec)
                    )
                    c_rms = float(np.sqrt(np.mean(chord ** 2))) + 1e-9
                    sir_db = float(rng.uniform(0.0, 11.0))
                    chord_s = (chord * ((active_rms * (10.0 ** (-sir_db / 20.0))) / c_rms)).astype(np.float32)
                    if rng.random() < 0.65:
                        inter_seg = np.stack([chord_s, -0.9 * chord_s], axis=1)
                        stereo_mode = "wide_harmony"
                    else:
                        inter_seg = np.stack([chord_s, chord_s], axis=1)
                    inter_full[s_samp:e_samp] = inter_seg
                    y = y + inter_full
                    applied_ops.append(f"interference:harmony:sir{sir_db:.1f}dB")

            f0, f1 = sample_span_to_frame_slice(s_samp, e_samp, sr_use, T)
            interventions[f0:f1, 4] = 1.0
            i_frame_rms = _frame_rms(inter_full, sr_use, T)
            for fi in range(f0, f1):
                ir = i_frame_rms[fi]
                vr = vocal_frame_rms[fi]
                if 20.0 * math.log10(ir + 1e-9) > -44.0 and (vr < 1e-3 or 20.0 * math.log10((vr + 1e-9) / (ir + 1e-9)) <= 16.0):
                    targets[fi, 4] = 1.0
                    severity[fi, 4] = float(np.clip(ir / (vr + ir + 1e-6), 0.1, 1.0))

        # --- Defect 1: Clipping (hard, soft, asymmetric, or PRE-ATTENUATED historical flat-top!) ---
        if "clipping" in chosen:
            s_samp, e_samp = _random_interval(0.30, 1.0)
            seg = y[s_samp:e_samp].copy()
            seg_peak = float(np.max(np.abs(seg)))
            if seg_peak > 0.02:
                clip_variant_roll = rng.random()
                if recipe_split == "test_unseen":
                    # Held-out clipping recipe: soft-knee tanh saturation OR asymmetric pre-attenuated clip
                    drive = float(rng.uniform(2.5, 5.0))
                    driven = seg * (drive / seg_peak)
                    if clip_variant_roll < 0.5:
                        sat = np.tanh(driven)
                        exceeded = np.abs(driven) >= 1.15
                        atten = float(rng.uniform(0.35, 0.75))
                        y[s_samp:e_samp] = (sat * atten).astype(np.float32)
                        applied_ops.append(f"clip:unseen_soft_tanh(drive={drive:.1f})")
                    else:
                        hi_rail = float(rng.uniform(0.50, 0.75))
                        lo_rail = -0.95
                        clipped = np.clip(driven, lo_rail, hi_rail)
                        exceeded = (driven >= hi_rail) | (driven <= lo_rail)
                        atten = float(rng.uniform(0.25, 0.55))
                        y[s_samp:e_samp] = (clipped * atten).astype(np.float32)
                        applied_ops.append(f"clip:unseen_asym_preatten(drive={drive:.1f},atten={atten:.2f})")
                elif clip_variant_roll < 0.40:
                    # Pre-attenuated historical flat-top clipping: clip -> attenuate!
                    drive = float(rng.uniform(2.2, 4.5))
                    driven = seg * (drive / seg_peak)
                    clipped = np.clip(driven, -1.0, 1.0)
                    exceeded = np.abs(driven) >= 1.0
                    atten = float(rng.uniform(0.22, 0.55))
                    y[s_samp:e_samp] = (clipped * atten).astype(np.float32)
                    applied_ops.append(f"clip:pre_attenuated(drive={drive:.1f},atten={atten:.2f})")
                elif clip_variant_roll < 0.75:
                    # Classic 0 dBFS hard clipping
                    drive = float(rng.uniform(2.0, 4.5))
                    driven = seg * (drive / seg_peak)
                    exceeded = np.abs(driven) >= 1.0
                    y[s_samp:e_samp] = np.clip(driven, -1.0, 1.0).astype(np.float32)
                    applied_ops.append(f"clip:hard(drive={drive:.1f})")
                else:
                    # Asymmetric clipping
                    drive = float(rng.uniform(2.2, 4.0))
                    driven = seg * (drive / seg_peak)
                    hi_rail = float(rng.uniform(0.55, 0.85))
                    lo_rail = -1.0
                    exceeded = (driven >= hi_rail) | (driven <= lo_rail)
                    y[s_samp:e_samp] = np.clip(driven, lo_rail, hi_rail).astype(np.float32)
                    applied_ops.append(f"clip:asym(drive={drive:.1f})")

                f0, f1 = sample_span_to_frame_slice(s_samp, e_samp, sr_use, T)
                interventions[f0:f1, 1] = 1.0
                # Severity-verified: only label frames where >= 1% of samples actually clipped!
                for fi in range(f0, f1):
                    fs, fe = frame_index_to_sample_span(fi, sr_use, n_total)
                    ov_s = max(fs, s_samp) - s_samp
                    ov_e = min(fe, e_samp) - s_samp
                    if ov_e > ov_s:
                        frac = float(np.mean(exceeded[ov_s:ov_e]))
                        if frac >= 0.01:
                            targets[fi, 1] = 1.0
                            severity[fi, 1] = float(np.clip(frac * 5.0, 0.1, 1.0))

    # Final safety clip at [-1.0, 1.0] ONLY if summing caused rare overshoot
    peak_final = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak_final > 1.0:
        # Attenuate gently instead of introducing unlabeled clipping!
        y = (y * (0.99 / peak_final)).astype(np.float32)

    return CorruptedSample(
        stereo=y.astype(np.float32),
        sr=sr_use,
        targets=targets,
        validity_mask=validity,
        intervention_mask=interventions,
        severity_mask=severity,
        gt_vocal_span_sec=gt_vocal_span_sec,
        metadata={
            "is_clean_example": bool(is_clean_example),
            "recipe_split": recipe_split,
            "effective_bandwidth_hz": float(bw_hz),
            "stereo_mode": stereo_mode,
            "base_rms_db": round(base_rms_db, 2),
            "pad_head_frames": pad_head_frames,
            "pad_tail_frames": pad_tail_frames,
            "applied_ops": applied_ops,
        },
    )


def apply_post_bandwidth_counterfactual(
    sample: CorruptedSample,
    cutoff_hz: float = 7600.0,
) -> CorruptedSample:
    """
    Create a true paired bandwidth counterfactual from an already-generated
    CorruptedSample by low-pass filtering the finalized waveform AFTER all
    corruptions (including clipping). Preserves identical RNG, corruption
    composition, clean prevalence, and exact targets/masks.
    """
    filtered = _fft_bandpass(sample.stereo, sample.sr, 0.0, cutoff_hz)
    pk = float(np.max(np.abs(filtered))) if len(filtered) > 0 else 0.0
    if pk > 1.0:
        filtered = (filtered * (0.99 / pk)).astype(np.float32)
    return CorruptedSample(
        stereo=filtered.astype(np.float32),
        sr=sample.sr,
        targets=sample.targets.copy(),
        validity_mask=sample.validity_mask.copy(),
        intervention_mask=sample.intervention_mask.copy(),
        severity_mask=sample.severity_mask.copy(),
        gt_vocal_span_sec=sample.gt_vocal_span_sec,
        metadata={
            **sample.metadata,
            "effective_bandwidth_hz": float(cutoff_hz),
            "counterfactual_post_lpf_hz": float(cutoff_hz),
        },
    )
