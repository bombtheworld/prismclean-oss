"""
Vocal / Audio Dataset Adapter for PrismClean OSS.

Designed for TTS, voice cloning, and singing voice conversion datasets:
- Decodes WAV natively via Python stdlib (zero subprocess overhead when SR matches)
  and decodes MP4/M4A/MP3/FLAC/AAC/OGG via macOS afconvert or ffmpeg.
- Adaptive energy-valley VAD slicer producing configurable vocal phrase spans.
- Extracts a transparent 10-D acoustic quality tensor (all formulas & limitations
  documented in describe_config() and manifest.json).
- Pure-NumPy STFT Mid-Side center-channel vocal isolation (auto-bypassed for mono),
  85Hz high-pass filter, non-destructive frame-level head/tail trimming with a
  configurable safety collar (default 60ms) to preserve weak consonants/phrase tails,
  soft-knee peak limiting, and uniform RMS loudness normalization.
- Never modifies source files; records full reversible boundary metadata per slice.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import glob
import math
import os
import shutil
import subprocess
import tempfile
import unicodedata
import wave
import numpy as np

from prismclean.core.pipeline import CleanDecision, DataRecord, DatasetAdapter
from prismclean.core.review import assert_non_destructive_output_file, compute_file_sha256
from prismclean.core.speaker import (
    SpeakerEmbedder,
    create_speaker_embedder,
    score_speaker_consistency,
    validate_min_sim,
)


AUDIO_EXTS = (".wav", ".mp4", ".m4a", ".mp3", ".flac", ".aac", ".ogg")


def _fs_key(text: str) -> str:
    """Canonical filesystem comparison key (Unicode NFD + casefold) for macOS/Windows/Linux safety."""
    return unicodedata.normalize("NFD", text.casefold())


def _read_wav_pcm_stereo(filepath: str) -> Tuple[np.ndarray, int]:
    """Read an uncompressed PCM WAV file directly via stdlib wave as float32 [N, 2]."""
    with wave.open(filepath, "rb") as w:
        nch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    if nch == 1:
        stereo = np.stack([pcm, pcm], axis=1)
    else:
        stereo = pcm.reshape(-1, nch)[:, :2]
    return stereo, sr


def _detect_decoder_backend(filepath: str, target_sr: int = 44100) -> str:
    """Identify which decoder backend will be used for filepath at target_sr."""
    if os.path.splitext(filepath)[1].lower() == ".wav":
        try:
            with wave.open(filepath, "rb") as w:
                if w.getframerate() == target_sr and w.getsampwidth() in (1, 2, 4):
                    return "stdlib_wav"
        except Exception:
            pass
    if shutil.which("afconvert"):
        return "afconvert"
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    return "unknown"


def _decode_to_stereo_float(filepath: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    """Decode audio file to float32 array shaped [N, 2] at target_sr."""
    if os.path.splitext(filepath)[1].lower() == ".wav":
        try:
            stereo, sr = _read_wav_pcm_stereo(filepath)
            if sr == target_sr:
                return stereo, sr
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "decoded.wav")
        used_afconvert = False
        if shutil.which("afconvert"):
            res = subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", f"LEI16@{target_sr}", filepath, wav_path],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and os.path.exists(wav_path):
                used_afconvert = True

        if not used_afconvert:
            if not shutil.which("ffmpeg"):
                raise RuntimeError(
                    f"Cannot decode/resample {filepath}: neither afconvert nor ffmpeg found in PATH."
                )
            res = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", filepath, "-vn",
                    "-ar", str(target_sr), "-ac", "2", "-sample_fmt", "s16", wav_path,
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to decode {filepath}: {res.stderr.strip()}")

        return _read_wav_pcm_stereo(wav_path)


def _write_wav_atomic(path: str, data: np.ndarray, sr: int, nch: int) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    clipped = np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32)
    pcm = (clipped * 32767.0).astype(np.int16)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_tmp_", suffix=".wav")
    os.close(fd)
    try:
        with wave.open(tmp_path, "wb") as w:
            w.setnchannels(nch)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _write_mono_wav(path: str, mono: np.ndarray, sr: int) -> None:
    _write_wav_atomic(path, mono, sr, nch=1)


def _write_stereo_wav(path: str, stereo: np.ndarray, sr: int) -> None:
    _write_wav_atomic(path, stereo, sr, nch=2)


def _stft_center_isolate_and_hpf(
    stereo: np.ndarray,
    sr: int,
    side_suppress: float = 1.65,
    hpf_hz: float = 85.0,
) -> np.ndarray:
    """
    Pure-NumPy STFT Center-Channel Vocal Isolation + High-Pass Filter.
    Uses a smooth Mid-Side Wiener mask |Mid|^2 / (|Mid|^2 + alpha * |Side|^2)
    with a 0.20 floor to attenuate stereo-panned backing harmonies & reverb.
    When input is mono (|Side| == 0), mask == 1.0 so only the gentle HPF applies.
    """
    L = stereo[:, 0].astype(np.float64)
    R = stereo[:, 1].astype(np.float64)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)

    n_fft = 2048
    hop = 512
    n_samples = len(mid)
    if n_samples < n_fft:
        return mid.astype(np.float32)

    pad = n_fft
    mid_p = np.pad(mid, (pad, pad))
    side_p = np.pad(side, (pad, pad))
    win = np.hanning(n_fft)

    num_frames = 1 + (len(mid_p) - n_fft) // hop
    stride = mid_p.strides[0]
    shape = (num_frames, n_fft)
    strides = (hop * stride, stride)
    mid_frames = np.lib.stride_tricks.as_strided(mid_p, shape=shape, strides=strides) * win
    side_frames = np.lib.stride_tricks.as_strided(side_p, shape=shape, strides=strides) * win

    M = np.fft.rfft(mid_frames, axis=1)
    S = np.fft.rfft(side_frames, axis=1)

    mag_m2 = (M.real ** 2) + (M.imag ** 2)
    mag_s2 = (S.real ** 2) + (S.imag ** 2)

    mask = mag_m2 / (mag_m2 + side_suppress * mag_s2 + 1e-12)
    mask = 0.20 + 0.80 * mask

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hpf = 1.0 / (1.0 + (hpf_hz / np.maximum(freqs, 1.0)) ** 4)
    hpf[0] = 0.0

    cleaned_frames = np.fft.irfft(M * mask * hpf[None, :], n=n_fft, axis=1) * win

    out = np.zeros(len(mid_p), dtype=np.float64)
    win_sum = np.zeros(len(mid_p), dtype=np.float64)
    win2 = win * win
    for i in range(num_frames):
        s0 = i * hop
        out[s0 : s0 + n_fft] += cleaned_frames[i]
        win_sum[s0 : s0 + n_fft] += win2

    out = out / np.maximum(win_sum, 1e-8)
    return out[pad : pad + n_samples].astype(np.float32)


def apply_cosine_fades(mono: np.ndarray, sr: int, fade_sec: float = 0.015) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out at slice boundaries."""
    y = mono.astype(np.float64, copy=True)
    fade = min(int(round(sr * fade_sec)), len(y) // 6)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade)))
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y.astype(mono.dtype if mono.dtype in (np.float32, np.float64) else np.float32)


def analyze_vocal_frames(
    mono: np.ndarray,
    sr: int,
    win_sec: float = 0.05,
    hop_sec: float = 0.01,
    rms_thresh_db: float = -28.0,
    sf_thresh: float = 0.15,
    hf4k_thresh: float = 0.30,
) -> Dict[str, Any]:
    """
    Compute frame-level (default 50ms window, 10ms hop) acoustic metrics to identify
    silent, breathy, or broadband-noisy heads/tails and internal gaps.
    """
    y = np.asarray(mono, dtype=np.float64)
    win = max(64, int(round(sr * win_sec)))
    hop = max(16, int(round(sr * hop_sec)))
    if len(y) < win:
        return {
            "num_frames": 0,
            "win": win,
            "hop": hop,
            "good_mask": np.zeros(0, dtype=bool),
            "rms_db": np.zeros(0, dtype=np.float64),
            "spectral_flatness": np.zeros(0, dtype=np.float64),
            "hf4k": np.zeros(0, dtype=np.float64),
            "lead_bad_sec": 0.0,
            "trail_bad_sec": 0.0,
            "max_interior_bad_sec": 0.0,
            "bad_frame_ratio": 0.0,
        }

    nf = 1 + (len(y) - win) // hop
    stride = y.strides[0]
    hann = np.hanning(win)
    frames = np.lib.stride_tricks.as_strided(y, shape=(nf, win), strides=(hop * stride, stride))

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    rms_db = 20.0 * np.log10(rms + 1e-9)

    spec = np.abs(np.fft.rfft(frames * hann[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    tot_e = np.sum(spec, axis=1) + 1e-12
    hf4k = np.sum(spec[:, freqs >= 4000.0], axis=1) / tot_e

    vband_mask = (freqs >= 300.0) & (freqs <= 6000.0)
    if np.any(vband_mask):
        vband = spec[:, vband_mask] + 1e-12
        geom_mean = np.exp(np.mean(np.log(vband), axis=1))
        arith_mean = np.mean(vband, axis=1)
        sf = geom_mean / (arith_mean + 1e-12)
    else:
        sf = np.ones(nf, dtype=np.float64)

    good = (rms_db >= rms_thresh_db) & (sf <= sf_thresh) & (hf4k <= hf4k_thresh)

    lead_bad = 0
    while lead_bad < nf and not good[lead_bad]:
        lead_bad += 1
    trail_bad = 0
    while trail_bad < nf and not good[nf - 1 - trail_bad]:
        trail_bad += 1

    max_int_bad = 0
    cur = 0
    for g in good[lead_bad : max(lead_bad, nf - trail_bad)]:
        if not g:
            cur += 1
            if cur > max_int_bad:
                max_int_bad = cur
        else:
            cur = 0

    return {
        "num_frames": nf,
        "win": win,
        "hop": hop,
        "good_mask": good,
        "rms_db": rms_db,
        "spectral_flatness": sf,
        "hf4k": hf4k,
        "lead_bad_sec": round(lead_bad * hop_sec, 4),
        "trail_bad_sec": round(trail_bad * hop_sec, 4),
        "max_interior_bad_sec": round(max_int_bad * hop_sec, 4),
        "bad_frame_ratio": round(float(np.mean(~good)), 4),
    }


def trim_and_split_vocal_frames(
    mono: np.ndarray,
    sr: int,
    win_sec: float = 0.05,
    hop_sec: float = 0.01,
    rms_thresh_db: float = -28.0,
    sf_thresh: float = 0.15,
    hf4k_thresh: float = 0.30,
    min_gap_split_sec: float = 0.30,
    min_slice_sec: float = 2.0,
    trim_pad_sec: float = 0.06,
) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
    """
    Split a vocal segment on internal silent/breath gaps >= min_gap_split_sec
    and trim leading/trailing bad frames while keeping a safety collar (trim_pad_sec)
    to protect weak consonants and natural phrase tails.
    """
    info = analyze_vocal_frames(
        mono,
        sr,
        win_sec=win_sec,
        hop_sec=hop_sec,
        rms_thresh_db=rms_thresh_db,
        sf_thresh=sf_thresh,
        hf4k_thresh=hf4k_thresh,
    )
    nf = info["num_frames"]
    if nf == 0:
        return [], info

    good = info["good_mask"].copy()
    win = info["win"]
    hop = info["hop"]
    min_gap_frames = max(1, int(round(min_gap_split_sec / hop_sec)))
    pad_samples = max(0, int(round(trim_pad_sec * sr)))

    # Close brief internal dips shorter than min_gap_split_sec
    i = 0
    while i < nf:
        if not good[i]:
            j = i
            while j < nf and not good[j]:
                j += 1
            if i > 0 and j < nf and (j - i) < min_gap_frames:
                good[i:j] = True
            i = j
        else:
            i += 1

    spans: List[Tuple[int, int]] = []
    min_samples = int(round(min_slice_sec * sr))
    i = 0
    while i < nf:
        if good[i]:
            j = i
            while j < nf and good[j]:
                j += 1
            s_samp = max(0, i * hop - pad_samples)
            e_samp = min(len(mono), (j - 1) * hop + win + pad_samples)
            if (e_samp - s_samp) >= min_samples:
                spans.append((s_samp, e_samp))
            i = j
        else:
            i += 1

    return spans, info


def trim_vocal_head_tail(
    mono: np.ndarray,
    sr: int,
    win_sec: float = 0.05,
    hop_sec: float = 0.01,
    rms_thresh_db: float = -28.0,
    sf_thresh: float = 0.15,
    hf4k_thresh: float = 0.30,
    min_slice_sec: float = 1.5,
    trim_pad_sec: float = 0.06,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Non-destructively trim leading/trailing bad frames from a slice with a safety
    collar (trim_pad_sec) protecting weak consonants and natural tails.
    Returns (trimmed_mono, metadata_dict_with_exact_offsets).
    """
    info = analyze_vocal_frames(
        mono,
        sr,
        win_sec=win_sec,
        hop_sec=hop_sec,
        rms_thresh_db=rms_thresh_db,
        sf_thresh=sf_thresh,
        hf4k_thresh=hf4k_thresh,
    )
    nf = info["num_frames"]
    good = info["good_mask"]
    n_total = len(mono)
    default_meta = {
        **info,
        "trimmed": False,
        "kept_start_samp": 0,
        "kept_end_samp": n_total,
        "detected_start_samp": 0,
        "detected_end_samp": n_total,
        "trim_head_samp": 0,
        "trim_tail_samp": 0,
        "trim_head_sec": 0.0,
        "trim_tail_sec": 0.0,
        "trim_pad_sec": round(trim_pad_sec, 4),
    }
    if nf == 0 or not np.any(good):
        return mono, default_meta

    pad_samples = max(0, int(round(trim_pad_sec * sr)))
    first_good = int(np.argmax(good))
    last_good = nf - 1 - int(np.argmax(good[::-1]))
    detected_s = first_good * info["hop"]
    detected_e = min(n_total, last_good * info["hop"] + info["win"])
    s_samp = max(0, detected_s - pad_samples)
    e_samp = min(n_total, detected_e + pad_samples)

    if (e_samp - s_samp) < int(round(min_slice_sec * sr)):
        return mono, default_meta

    head_trim_samp = int(s_samp)
    tail_trim_samp = int(n_total - e_samp)
    head_trim_sec = round(head_trim_samp / sr, 4)
    tail_trim_sec = round(tail_trim_samp / sr, 4)
    meta = {
        **info,
        "trimmed": (s_samp > 0 or e_samp < n_total),
        "kept_start_samp": s_samp,
        "kept_end_samp": e_samp,
        "detected_start_samp": int(detected_s),
        "detected_end_samp": int(detected_e),
        "trim_head_samp": head_trim_samp,
        "trim_tail_samp": tail_trim_samp,
        "trim_head_sec": head_trim_sec,
        "trim_tail_sec": tail_trim_sec,
        "trim_pad_sec": round(trim_pad_sec, 4),
    }
    return mono[s_samp:e_samp], meta


def _normalize_and_limit(
    mono: np.ndarray,
    sr: int,
    target_rms_db: float = -18.5,
    peak_ceiling_db: float = -1.5,
    fade_sec: float = 0.015,
) -> Tuple[np.ndarray, float, float]:
    """
    Uniform RMS loudness normalization + smooth tanh soft-knee peak limiter
    + raised-cosine edge fades. Guarantees zero 0 dBFS clipping.
    """
    if len(mono) == 0:
        return np.zeros(0, dtype=np.float32), -180.0, -180.0
    y = mono.astype(np.float64) - float(np.mean(mono))

    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / rms, 10.0 ** (14.0 / 20.0))
    y = y * gain

    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    knee = ceiling * 0.78
    abs_y = np.abs(y)
    over = abs_y > knee
    if np.any(over):
        excess = (abs_y[over] - knee) / (ceiling - knee)
        y[over] = np.sign(y[over]) * (knee + (ceiling - knee) * np.tanh(excess))

    y = apply_cosine_fades(y, sr, fade_sec=fade_sec)

    out_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-9)
    out_peak_db = 20.0 * math.log10(float(np.max(np.abs(y))) + 1e-9)
    return y.astype(np.float32), out_rms_db, out_peak_db


class AudioVocalAdapter(DatasetAdapter):
    """Voice dataset quality gate & non-destructive auto-cutter adapter."""

    domain_name = "audio_vocal"

    def __init__(
        self,
        target_sr: int = 44100,
        min_slice_sec: float = 2.5,
        max_slice_sec: float = 8.5,
        target_rms_db: float = -18.5,
        peak_ceiling_db: float = -1.5,
        side_suppress: float = 1.65,
        *,
        trim_subslice_edges: bool = True,
        trim_pad_sec: float = 0.06,
        frame_win_sec: float = 0.05,
        frame_hop_sec: float = 0.01,
        frame_rms_thresh_db: float = -28.0,
        frame_sf_thresh: float = 0.15,
        frame_hf4k_thresh: float = 0.30,
        min_gap_split_sec: float = 0.30,
        edge_fade_sec: float = 0.015,
        # Transparent, user-configurable hard guardrail thresholds
        max_clip_rate: float = 0.0025,
        max_low_mid_ratio: float = 0.48,
        min_lr_corr_for_side_flag: float = 0.42,
        max_side_mid_ratio: float = 0.58,
        min_rms_db: float = -34.0,
        max_spectral_flatness: float = 0.35,
        # Optional pluggable speaker/timbre consistency outlier filter (disabled by default)
        speaker_backend: Optional[str] = None,
        speaker_embedder: Optional[SpeakerEmbedder] = None,
        speaker_min_sim: Optional[float] = None,
        speaker_ref_path: Optional[str] = None,
        speaker_model_dir: Optional[str] = None,
        speaker_min_ref_slices: int = 3,
    ):
        for name, val in (
            ("min_slice_sec", min_slice_sec),
            ("max_slice_sec", max_slice_sec),
            ("target_rms_db", target_rms_db),
            ("peak_ceiling_db", peak_ceiling_db),
            ("side_suppress", side_suppress),
            ("trim_pad_sec", trim_pad_sec),
            ("frame_win_sec", frame_win_sec),
            ("frame_hop_sec", frame_hop_sec),
            ("frame_rms_thresh_db", frame_rms_thresh_db),
            ("frame_sf_thresh", frame_sf_thresh),
            ("frame_hf4k_thresh", frame_hf4k_thresh),
            ("min_gap_split_sec", min_gap_split_sec),
            ("edge_fade_sec", edge_fade_sec),
            ("max_clip_rate", max_clip_rate),
            ("max_low_mid_ratio", max_low_mid_ratio),
            ("min_lr_corr_for_side_flag", min_lr_corr_for_side_flag),
            ("max_side_mid_ratio", max_side_mid_ratio),
            ("min_rms_db", min_rms_db),
            ("max_spectral_flatness", max_spectral_flatness),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")

        if isinstance(target_sr, bool) or not isinstance(target_sr, int) or target_sr <= 0:
            raise ValueError(f"target_sr must be a positive integer, got {target_sr!r}")
        if min_slice_sec <= 0.0:
            raise ValueError(f"min_slice_sec must be > 0, got {min_slice_sec!r}")
        if max_slice_sec <= 0.0 or max_slice_sec < min_slice_sec:
            raise ValueError(
                f"max_slice_sec ({max_slice_sec!r}) must be > 0 and >= min_slice_sec ({min_slice_sec!r})"
            )
        if trim_pad_sec < 0.0:
            raise ValueError(f"trim_pad_sec must be >= 0, got {trim_pad_sec!r}")
        if frame_win_sec <= 0.0 or frame_hop_sec <= 0.0 or min_gap_split_sec <= 0.0:
            raise ValueError("frame_win_sec, frame_hop_sec, and min_gap_split_sec must be > 0")
        if edge_fade_sec < 0.0:
            raise ValueError(f"edge_fade_sec must be >= 0, got {edge_fade_sec!r}")
        if side_suppress < 0.0:
            raise ValueError(f"side_suppress must be >= 0, got {side_suppress!r}")
        if not (0.0 <= max_clip_rate <= 1.0):
            raise ValueError(f"max_clip_rate must be in [0, 1], got {max_clip_rate!r}")
        if not (0.0 <= max_low_mid_ratio <= 1.0):
            raise ValueError(f"max_low_mid_ratio must be in [0, 1], got {max_low_mid_ratio!r}")
        if max_side_mid_ratio < 0.0:
            raise ValueError(f"max_side_mid_ratio must be >= 0, got {max_side_mid_ratio!r}")
        if not (0.0 <= max_spectral_flatness <= 1.0):
            raise ValueError(f"max_spectral_flatness must be in [0, 1], got {max_spectral_flatness!r}")

        self.target_sr = target_sr
        self.min_slice_sec = min_slice_sec
        self.max_slice_sec = max_slice_sec
        self.target_rms_db = target_rms_db
        self.peak_ceiling_db = peak_ceiling_db
        self.side_suppress = side_suppress
        self.trim_subslice_edges = trim_subslice_edges
        self.trim_pad_sec = trim_pad_sec
        self.frame_win_sec = frame_win_sec
        self.frame_hop_sec = frame_hop_sec
        self.frame_rms_thresh_db = frame_rms_thresh_db
        self.frame_sf_thresh = frame_sf_thresh
        self.frame_hf4k_thresh = frame_hf4k_thresh
        self.min_gap_split_sec = min_gap_split_sec
        self.edge_fade_sec = edge_fade_sec
        self.max_clip_rate = max_clip_rate
        self.max_low_mid_ratio = max_low_mid_ratio
        self.min_lr_corr_for_side_flag = min_lr_corr_for_side_flag
        self.max_side_mid_ratio = max_side_mid_ratio
        self.min_rms_db = min_rms_db
        self.max_spectral_flatness = max_spectral_flatness

        # Validate & configure optional speaker-consistency filter
        norm_backend = (
            speaker_backend.strip().lower()
            if isinstance(speaker_backend, str) and speaker_backend.strip()
            else None
        )
        if norm_backend == "none":
            norm_backend = None
        if norm_backend is not None and speaker_embedder is not None:
            raise ValueError("Specify either speaker_backend or speaker_embedder, not both.")
        if isinstance(speaker_min_ref_slices, bool) or not isinstance(speaker_min_ref_slices, int) or speaker_min_ref_slices < 2:
            raise ValueError(
                f"speaker_min_ref_slices must be an integer >= 2, got {speaker_min_ref_slices!r}"
            )

        if speaker_embedder is not None:
            self._speaker_embedder: Optional[SpeakerEmbedder] = speaker_embedder
        elif norm_backend is not None:
            self._speaker_embedder = create_speaker_embedder(
                norm_backend, model_dir=speaker_model_dir
            )
        else:
            if speaker_min_sim is not None or speaker_ref_path is not None or speaker_model_dir is not None:
                raise ValueError(
                    "speaker_min_sim, speaker_ref_path, and speaker_model_dir require "
                    "an active speaker_backend or speaker_embedder."
                )
            self._speaker_embedder = None

        if self._speaker_embedder is not None:
            resolved_sim = (
                self._speaker_embedder.default_min_sim
                if speaker_min_sim is None
                else speaker_min_sim
            )
            self.speaker_min_sim: Optional[float] = validate_min_sim(resolved_sim)
        else:
            self.speaker_min_sim = None

        self.speaker_ref_path = speaker_ref_path
        self.speaker_model_dir = speaker_model_dir
        self.speaker_min_ref_slices = speaker_min_ref_slices
        self._last_speaker_summary: Optional[Dict[str, Any]] = None

    def prepare(self) -> None:
        if self._speaker_embedder is not None:
            self._speaker_embedder.prepare()
            if self.speaker_ref_path is not None and not os.path.isfile(self.speaker_ref_path):
                raise FileNotFoundError(
                    f"Speaker reference audio file not found: {self.speaker_ref_path}"
                )

    def describe_config(self) -> Dict[str, Any]:
        speaker_cfg: Dict[str, Any] = {"enabled": False}
        if self._speaker_embedder is not None:
            speaker_cfg = {
                "enabled": True,
                "min_sim": self.speaker_min_sim,
                "min_ref_slices": self.speaker_min_ref_slices,
                "reference_path": os.path.abspath(self.speaker_ref_path) if self.speaker_ref_path else None,
                "embedder": self._speaker_embedder.describe(),
            }
            if self._last_speaker_summary is not None:
                speaker_cfg["run_result"] = self._last_speaker_summary
        return {
            "target_sr": self.target_sr,
            "slicing": {
                "min_slice_sec": self.min_slice_sec,
                "max_slice_sec": self.max_slice_sec,
                "trim_subslice_edges": self.trim_subslice_edges,
                "trim_pad_sec": self.trim_pad_sec,
                "frame_win_sec": self.frame_win_sec,
                "frame_hop_sec": self.frame_hop_sec,
                "frame_rms_thresh_db": self.frame_rms_thresh_db,
                "frame_sf_thresh": self.frame_sf_thresh,
                "frame_hf4k_thresh": self.frame_hf4k_thresh,
                "min_gap_split_sec": self.min_gap_split_sec,
                "edge_fade_sec": self.edge_fade_sec,
            },
            "hard_guardrails": {
                "max_clip_rate": self.max_clip_rate,
                "max_low_mid_ratio": self.max_low_mid_ratio,
                "min_lr_corr_for_side_flag": self.min_lr_corr_for_side_flag,
                "max_side_mid_ratio": self.max_side_mid_ratio,
                "min_rms_db": self.min_rms_db,
                "max_spectral_flatness": self.max_spectral_flatness,
            },
            "normalization": {
                "target_rms_db": self.target_rms_db,
                "peak_ceiling_db": self.peak_ceiling_db,
                "side_suppress": self.side_suppress,
            },
            "speaker_filter": speaker_cfg,
            "limitations": [
                "Default thresholds are practical heuristics for pop/speech lead vocals, not universal ground truth.",
                "clip_rate checks |x| >= 0.998 and will not catch pre-attenuated flat-top clipping.",
                "low_mid_ratio (120-300Hz) may flag naturally deep bass/baritone voices; raise max_low_mid_ratio accordingly.",
                "side_mid_ratio / lr_corr apply to stereo inputs; mono files trivially score 0.0 / 1.0.",
                "max_spectral_flatness flags broadband noise/pure breath slices; whisper-only datasets may need a higher limit.",
            ],
        }

    def feature_spec(self) -> List[Tuple[str, str, float]]:
        return [
            ("rms_db", "平均响度 (RMS dBFS)", 1.1),
            ("peak_db", "峰值电平 (Peak dBFS)", 0.9),
            ("clip_rate", "削波爆音率 (|x|>=0.998)", 2.0),
            ("side_mid_ratio", "立体声和声/混响宽度 (Side/Mid)", 1.8),
            ("lr_corr", "主唱居中相关性 (L/R Corr)", 1.6),
            ("low_mid_ratio", "低中频能量占比 (120-300Hz)", 2.2),
            ("vocal_core_ratio", "人声核心频段占比 (300-4000Hz)", 1.5),
            ("high_air_ratio", "高频空气感占比 (>4kHz)", 0.8),
            ("spectral_flatness", "频谱平坦度 (400-4000Hz 活动帧中位)", 1.3),
            ("crest_factor_db", "动态峰值因子 (Crest dB)", 0.8),
        ]

    def _slice_active_segments_with_bounds(
        self, stereo: np.ndarray, sr: int
    ) -> List[Tuple[int, int, int, int]]:
        """
        Return list of (span_s, span_e, detected_s, detected_e) in analysis-timeline samples,
        where [detected_s, detected_e) are the VAD-detected active bounds clamped inside [span_s, span_e).
        """
        n_samples = len(stereo)
        win = max(1, int(round(sr * 0.025)))
        n_frames = n_samples // win
        if n_frames < 10:
            return []

        l_frames = stereo[: n_frames * win, 0].astype(np.float64).reshape(n_frames, win)
        r_frames = stereo[: n_frames * win, 1].astype(np.float64).reshape(n_frames, win)
        rms = np.sqrt(0.5 * (np.mean(l_frames ** 2, axis=1) + np.mean(r_frames ** 2, axis=1)))
        db = 20.0 * np.log10(rms + 1e-9)

        active_vals = db[db > -55.0]
        if len(active_vals) < 10:
            return []

        thresh = max(-38.0, float(np.percentile(active_vals, 15)) - 6.0)
        is_active = db > thresh

        # Close short pauses (< 0.35s)
        min_gap_frames = max(1, int(round(0.35 / 0.025)))
        closed = is_active.copy()
        i = 0
        while i < n_frames:
            if not closed[i]:
                j = i
                while j < n_frames and not closed[j]:
                    j += 1
                if i > 0 and j < n_frames and (j - i) < min_gap_frames:
                    closed[i:j] = True
                i = j
            else:
                i += 1

        raw_spans: List[Tuple[int, int]] = []
        i = 0
        while i < n_frames:
            if closed[i]:
                j = i
                while j < n_frames and closed[j]:
                    j += 1
                raw_spans.append((i, j))
                i = j
            else:
                i += 1

        min_f = max(1, int(round(self.min_slice_sec / 0.025)))
        min_samples = max(1, int(round(self.min_slice_sec * sr)))
        min_chunk_samples = min(min_samples, min_f * win)
        max_samples = max(min_chunk_samples, int(round(self.max_slice_sec * sr)))
        pad_samples = max(0, int(round(self.trim_pad_sec * sr)))
        # Include 1 VAD frame when pad_samples > 0 to absorb 25ms frame-boundary quantization
        vad_pad = (pad_samples + win) if pad_samples > 0 else 0
        final_spans: List[Tuple[int, int, int, int]] = []

        for span_idx, (s, e) in enumerate(raw_spans):
            raw_s_samp = s * win
            raw_e_samp = n_samples if e == n_frames else e * win
            if (raw_e_samp - raw_s_samp) < min_chunk_samples:
                continue

            left_limit = 0 if span_idx == 0 else ((raw_spans[span_idx - 1][1] + s) * win) // 2
            right_limit = (
                n_samples
                if span_idx == len(raw_spans) - 1
                else ((e + raw_spans[span_idx + 1][0]) * win) // 2
            )

            span_s = max(left_limit, raw_s_samp - vad_pad)
            span_e = min(right_limit, raw_e_samp + vad_pad)

            # If padding alone pushed a single unsplittable span past max_samples,
            # trim the excess symmetrically so duration never exceeds max_slice_sec.
            if (span_e - span_s) > max_samples and (span_e - span_s) < 2 * min_chunk_samples:
                excess = (span_e - span_s) - max_samples
                trim_l = excess // 2
                trim_r = excess - trim_l
                span_s += trim_l
                span_e -= trim_r

            cur = span_s
            while (span_e - cur) > max_samples:
                search_lo = cur + int(min_chunk_samples * 1.4)
                search_hi = min(span_e - min_chunk_samples, cur + max_samples)
                if search_hi <= search_lo:
                    cut = cur + max_samples
                else:
                    f_lo = max(0, min(n_frames - 1, search_lo // win))
                    f_hi = max(f_lo + 1, min(n_frames, (search_hi + win - 1) // win))
                    cut_f = f_lo + int(np.argmin(rms[f_lo:f_hi]))
                    cut = max(cur + min_chunk_samples, min(cur + max_samples, cut_f * win))
                if cut <= cur:
                    cut = cur + max_samples
                if (cut - cur) >= min_chunk_samples:
                    det_s = max(int(cur), min(int(cut), int(raw_s_samp)))
                    det_e = max(det_s, min(int(cut), int(raw_e_samp)))
                    final_spans.append((int(cur), int(cut), det_s, det_e))
                cur = cut

            if (span_e - cur) >= min_chunk_samples:
                det_s = max(int(cur), min(int(span_e), int(raw_s_samp)))
                det_e = max(det_s, min(int(span_e), int(raw_e_samp)))
                final_spans.append((int(cur), int(span_e), det_s, det_e))

        return final_spans

    def _slice_active_segments(self, stereo: np.ndarray, sr: int) -> List[Tuple[int, int]]:
        """
        Slice audio into active vocal phrase spans at silence/energy valleys.
        Uses stereo channel energy so phase-inverted / center-null segments (R == -L)
        inside hybrid recordings are explicitly extracted and quarantined rather than
        silently dropped. Applies the trim_pad_sec safety collar (+1 VAD frame for
        frame-grid quantization) BEFORE enforcing max_slice_sec so exported slices
        never exceed max_slice_sec while preserving weak consonant onsets and tails.
        """
        return [(s, e) for s, e, _, _ in self._slice_active_segments_with_bounds(stereo, sr)]

    def _compute_slice_features(self, seg: np.ndarray, sr: int) -> Tuple[Dict[str, float], List[str]]:
        L = seg[:, 0].astype(np.float64)
        R = seg[:, 1].astype(np.float64)
        mid = 0.5 * (L + R)
        side = 0.5 * (L - R)

        peak = float(np.max(np.abs(seg))) if len(seg) > 0 else 0.0
        peak_db = 20.0 * math.log10(peak + 1e-9)
        rms = float(np.sqrt(np.mean(mid ** 2))) if len(mid) > 0 else 0.0
        rms_db = 20.0 * math.log10(rms + 1e-9)
        clip_rate = float(np.mean(np.abs(seg) >= 0.998)) if len(seg) > 0 else 0.0

        side_rms = float(np.sqrt(np.mean(side ** 2))) if len(side) > 0 else 0.0
        side_mid_ratio = min(side_rms / (rms + 1e-9), 100.0)
        if float(np.std(L)) > 1e-7 and float(np.std(R)) > 1e-7:
            lr_corr = float(np.clip(np.corrcoef(L, R)[0, 1], -1.0, 1.0))
        else:
            lr_corr = 1.0

        spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) ** 2 if len(mid) > 0 else np.zeros(1)
        freqs = np.fft.rfftfreq(len(mid), 1.0 / sr) if len(mid) > 0 else np.zeros(1)
        tot_e = float(np.sum(spec)) + 1e-12

        low_mid_ratio = float(np.sum(spec[(freqs >= 120) & (freqs < 300)]) / tot_e)
        vocal_core_ratio = float(np.sum(spec[(freqs >= 300) & (freqs < 4000)]) / tot_e)
        high_air_ratio = float(np.sum(spec[freqs >= 4000]) / tot_e)

        # Frame-level median spectral flatness over active frames in the 400-4000 Hz vocal core.
        # Computing flatness per 50ms frame (25ms hop) avoids band-edge zero-bin poisoning on
        # band-limited hiss (e.g. 350-5500 Hz) and prevents transient unvoiced consonants (/s/, /f/)
        # from falsely flagging clean speech.
        sf_win = max(64, int(round(sr * 0.05)))
        sf_hop = max(16, int(round(sr * 0.025)))
        if len(mid) >= sf_win:
            nf = 1 + (len(mid) - sf_win) // sf_hop
            stride = mid.strides[0]
            frames = np.lib.stride_tricks.as_strided(
                mid, shape=(nf, sf_win), strides=(sf_hop * stride, stride)
            )
            f_rms = np.sqrt(np.mean(frames ** 2, axis=1))
            active_mask = f_rms >= max(1e-5, float(np.max(f_rms)) * 0.15)
            if np.any(active_mask):
                f_hann = np.hanning(sf_win)
                f_spec = np.abs(np.fft.rfft(frames[active_mask] * f_hann[None, :], axis=1)) ** 2
                f_freqs = np.fft.rfftfreq(sf_win, 1.0 / sr)
                vband_mask = (f_freqs >= 400.0) & (f_freqs <= 4000.0)
                if np.any(vband_mask):
                    vband = f_spec[:, vband_mask] + 1e-12
                    f_sf = np.exp(np.mean(np.log(vband), axis=1)) / (np.mean(vband, axis=1) + 1e-12)
                    spectral_flatness = float(np.median(f_sf))
                else:
                    spectral_flatness = 1.0
            else:
                spectral_flatness = 0.0
        else:
            vband_mask = (freqs >= 400.0) & (freqs <= 4000.0)
            if np.any(vband_mask):
                vband = spec[vband_mask] + 1e-12
                geom_mean = math.exp(float(np.mean(np.log(vband))))
                arith_mean = float(np.mean(vband))
                spectral_flatness = geom_mean / (arith_mean + 1e-12)
            else:
                spectral_flatness = 0.0
        crest_factor_db = peak_db - rms_db

        features = {
            "rms_db": rms_db,
            "peak_db": peak_db,
            "clip_rate": clip_rate,
            "side_mid_ratio": side_mid_ratio,
            "lr_corr": lr_corr,
            "low_mid_ratio": low_mid_ratio,
            "vocal_core_ratio": vocal_core_ratio,
            "high_air_ratio": high_air_ratio,
            "spectral_flatness": spectral_flatness,
            "crest_factor_db": crest_factor_db,
        }

        hard_flags: List[str] = []
        if clip_rate > self.max_clip_rate:
            hard_flags.append(f"严重削波爆音 ({clip_rate * 100:.2f}% > {self.max_clip_rate * 100:.2f}%)")
        if low_mid_ratio > self.max_low_mid_ratio:
            hard_flags.append(f"低中频能量过高 ({low_mid_ratio * 100:.0f}% > {self.max_low_mid_ratio * 100:.0f}%)")
        if lr_corr < self.min_lr_corr_for_side_flag and side_mid_ratio > self.max_side_mid_ratio:
            hard_flags.append(f"立体声和声/混响过宽 (Side/Mid={side_mid_ratio:.2f}, L/R={lr_corr:.2f})")
        if rms_db < self.min_rms_db:
            hard_flags.append(f"有效信号过弱 ({rms_db:.1f} < {self.min_rms_db:.1f} dBFS)")
        if spectral_flatness > self.max_spectral_flatness:
            hard_flags.append(f"宽带气声/底噪过高 (SF={spectral_flatness:.2f} > {self.max_spectral_flatness:.2f})")

        return features, hard_flags

    @staticmethod
    def _build_unique_prefixes(files: List[str]) -> List[str]:
        """Build deterministic, Unicode-NFD + case-insensitively unique slice ID prefixes."""
        raw_entries: List[Tuple[str, str]] = []
        stem_counts: Dict[str, int] = {}
        for fpath in files:
            base = os.path.basename(fpath)
            raw_stem, ext = os.path.splitext(base)
            clean_stem = raw_stem.replace(" ", "_")
            ext_tag = ext.lstrip(".").lower() or "raw"
            raw_entries.append((clean_stem, ext_tag))
            key = _fs_key(clean_stem)
            stem_counts[key] = stem_counts.get(key, 0) + 1

        assigned_keys: set[str] = set()
        prefixes: List[str] = []
        for clean_stem, ext_tag in raw_entries:
            base_prefix = (
                clean_stem
                if stem_counts[_fs_key(clean_stem)] == 1
                else f"{clean_stem}_{ext_tag}"
            )
            candidate = base_prefix
            suffix = 2
            while _fs_key(candidate) in assigned_keys:
                candidate = f"{base_prefix}__{suffix}"
                suffix += 1
            assigned_keys.add(_fs_key(candidate))
            prefixes.append(candidate)
        return prefixes

    def extract(self, input_path: str) -> List[DataRecord]:
        if os.path.isdir(input_path):
            files = sorted(
                f for f in glob.glob(os.path.join(input_path, "*"))
                if os.path.isfile(f) and os.path.splitext(f)[1].lower() in AUDIO_EXTS
            )
        else:
            files = [input_path]

        prefixes = self._build_unique_prefixes(files)
        pad_samp = max(0, int(round(self.trim_pad_sec * self.target_sr)))
        records: List[DataRecord] = []
        self._last_speaker_summary = None
        for fpath, prefix in zip(files, prefixes):
            abs_src = os.path.abspath(fpath)
            base = os.path.basename(fpath)
            src_sha256 = compute_file_sha256(abs_src) if os.path.isfile(abs_src) else None
            st_src = os.stat(abs_src) if os.path.isfile(abs_src) else None
            decoder_backend = _detect_decoder_backend(abs_src, target_sr=self.target_sr)
            stereo, sr = _decode_to_stereo_float(fpath, target_sr=self.target_sr)
            spans = self._slice_active_segments_with_bounds(stereo, sr)

            for idx, (s0, s1, det_s, det_e) in enumerate(spans, start=1):
                seg = stereo[s0:s1]
                raw_start_samp = int(s0)
                raw_end_samp = int(s1)
                raw_start = round(raw_start_samp / sr, 4)
                raw_end = round(raw_end_samp / sr, 4)
                raw_dur = round((raw_end_samp - raw_start_samp) / sr, 4)
                feats, flags = self._compute_slice_features(seg, sr)
                records.append(
                    DataRecord(
                        record_id=f"{prefix}_slice_{idx:03d}",
                        source=base,
                        features=feats,
                        payload={"stereo": seg, "sr": sr},
                        hard_flags=flags,
                        metadata={
                            "source_path": abs_src,
                            "source_sha256": src_sha256,
                            "source_size_bytes": int(st_src.st_size) if st_src else None,
                            "source_mtime_ns": int(st_src.st_mtime_ns) if st_src else None,
                            "decoder_backend": decoder_backend,
                            "sample_rate": sr,
                            "raw_start_samp": raw_start_samp,
                            "raw_end_samp": raw_end_samp,
                            "vad_detected_start_samp": int(det_s),
                            "vad_detected_end_samp": int(det_e),
                            "raw_start_sec": raw_start,
                            "raw_end_sec": raw_end,
                            "raw_duration_sec": raw_dur,
                            "trimmed": False,
                            "trim_head_samp": 0,
                            "trim_tail_samp": 0,
                            "trim_pad_samp": pad_samp,
                            "trim_head_sec": 0.0,
                            "trim_tail_sec": 0.0,
                            "trim_pad_sec": round(self.trim_pad_sec, 4),
                            "trimmed_start_samp": raw_start_samp,
                            "trimmed_end_samp": raw_end_samp,
                            "trim_detected_start_samp": int(det_s),
                            "trim_detected_end_samp": int(det_e),
                            "actual_trim_pad_head_samp": int(det_s - raw_start_samp),
                            "actual_trim_pad_tail_samp": int(raw_end_samp - det_e),
                            "trimmed_start_sec": raw_start,
                            "trimmed_end_sec": raw_end,
                            "duration_sec": raw_dur,
                        },
                    )
                )

        if self._speaker_embedder is not None and records:
            self._apply_speaker_consistency_filter(records)

        return records

    def _apply_speaker_consistency_filter(self, records: List[DataRecord]) -> None:
        """
        Evaluate optional speaker/timbre consistency strictly outside the 10-D acoustic
        feature matrix. Preserves all pre-existing acoustic hard_flags.
        """
        assert self._speaker_embedder is not None and self.speaker_min_sim is not None
        self._speaker_embedder.prepare()

        ref_emb = None
        if self.speaker_ref_path is not None:
            if not os.path.isfile(self.speaker_ref_path):
                raise FileNotFoundError(
                    f"Speaker reference audio file not found: {self.speaker_ref_path}"
                )
            ref_stereo, ref_sr = _decode_to_stereo_float(
                self.speaker_ref_path, target_sr=self.target_sr
            )
            ref_mono = 0.5 * (ref_stereo[:, 0] + ref_stereo[:, 1])
            ref_emb = self._speaker_embedder.embed(ref_mono, ref_sr)

        embeddings = []
        eligible_mask = []
        for rec in records:
            seg = rec.payload["stereo"]
            sr = rec.payload["sr"]
            mono = 0.5 * (seg[:, 0] + seg[:, 1])
            embeddings.append(self._speaker_embedder.embed(mono, sr))
            # Never allow acoustically hard-flagged slices to pollute the dataset centroid
            eligible_mask.append(len(rec.hard_flags) == 0)

        res = score_speaker_consistency(
            embeddings,
            eligible_mask,
            backend_name=self._speaker_embedder.name,
            is_neural_verification=self._speaker_embedder.is_neural_verification,
            min_sim=self.speaker_min_sim,
            reference_embedding=ref_emb,
            min_ref_slices=self.speaker_min_ref_slices,
        )

        self._last_speaker_summary = {
            "status": res.status,
            "backend": res.backend,
            "is_neural_verification": res.is_neural_verification,
            "centroid_source": res.centroid_source,
            "min_sim": res.min_sim,
            "eligible_count": res.eligible_count,
            "valid_embed_count": res.valid_embed_count,
            "outlier_count": res.outlier_count,
            "abstain_reason": res.abstain_reason,
            **res.extra,
        }

        for rec, item in zip(records, res.items):
            rec.metadata.update(
                {
                    "speaker_backend": res.backend,
                    "speaker_is_neural_verification": res.is_neural_verification,
                    "speaker_filter_status": res.status,
                    "speaker_centroid_source": res.centroid_source,
                    "speaker_similarity": round(item.similarity, 4) if item.similarity is not None else None,
                    "speaker_min_sim": res.min_sim,
                    "speaker_outlier": bool(item.is_outlier),
                    "speaker_embed_valid": bool(item.embed_valid),
                    "speaker_embed_reason": item.embed_reason,
                }
            )
            if item.is_outlier and item.similarity is not None:
                if res.is_neural_verification:
                    rec.hard_flags.append(
                        f"说话人特征偏离 (cos={item.similarity:.3f} < {res.min_sim:.2f}, {res.backend})"
                    )
                else:
                    rec.hard_flags.append(
                        f"音色/通道一致性偏离 (MFCC cos={item.similarity:.3f} < {res.min_sim:.2f})"
                    )

    def repair_and_export(
        self,
        decisions: List[CleanDecision],
        output_dir: str,
    ) -> Dict[str, Any]:
        out_abs = os.path.abspath(output_dir)
        clean_dir = os.path.join(out_abs, "cleaned")
        quarantine_dir = os.path.join(out_abs, "quarantine")
        if os.path.islink(out_abs) or os.path.islink(clean_dir) or os.path.islink(quarantine_dir):
            raise ValueError(
                f"Refusing to write through symlinked output/artifact directory under: {out_abs}"
            )

        # Atomic non-destructive pre-flight guard: refuse before writing any byte if
        # any planned export collides with source directories, source paths (NFD + case-insensitive),
        # source inodes (hardlinks), or another planned export path.
        clean_real = os.path.realpath(clean_dir)
        quar_real = os.path.realpath(quarantine_dir)
        clean_key = _fs_key(clean_real)
        quar_key = _fs_key(quar_real)
        source_keys: set[str] = set()
        source_inodes: set[Tuple[int, int]] = set()
        for d in decisions:
            src = d.record.metadata.get("source_path")
            if src:
                src_real = os.path.realpath(src)
                source_keys.add(_fs_key(src_real))
                if os.path.exists(src_real):
                    st = os.stat(src_real)
                    source_inodes.add((st.st_dev, st.st_ino))
                if _fs_key(os.path.realpath(os.path.dirname(src_real))) in (clean_key, quar_key):
                    raise ValueError(
                        f"Refusing to write into directory containing source audio: {src}"
                    )

        planned_keys: set[str] = set()
        for non_wav_dest in (
            os.path.join(out_abs, "manifest.json"),
            os.path.join(out_abs, f"prismclean_{self.domain_name}.npz"),
            os.path.join(out_abs, "report.html"),
        ):
            assert_non_destructive_output_file(non_wav_dest, source_keys, source_inodes)

        for d in decisions:
            target_dir = quarantine_dir if d.status == "quarantine" else clean_dir
            planned_path = os.path.join(target_dir, f"{d.record.record_id}.wav")
            if os.path.islink(planned_path):
                raise ValueError(f"Refusing to overwrite symlinked output target: {planned_path}")
            planned_real = os.path.realpath(planned_path)
            planned_key = _fs_key(planned_real)
            if planned_key in source_keys:
                raise ValueError(f"Refusing to overwrite input source file: {planned_real}")
            if os.path.exists(planned_real):
                st_out = os.stat(planned_real)
                if (st_out.st_dev, st_out.st_ino) in source_inodes:
                    raise ValueError(
                        f"Refusing to overwrite hardlink/same-inode target of source audio: {planned_real}"
                    )
            if planned_key in planned_keys:
                raise ValueError(
                    f"Duplicate export path detected (NFD+case-insensitive) for record_id={d.record.record_id!r}: {planned_real}"
                )
            planned_keys.add(planned_key)

        os.makedirs(clean_dir, exist_ok=True)
        os.makedirs(quarantine_dir, exist_ok=True)

        kept_sec = 0.0
        quarantined_sec = 0.0
        trimmed_count = 0
        total_trimmed_sec = 0.0
        out_rms_list: List[float] = []
        out_peak_list: List[float] = []

        for d in decisions:
            seg = d.record.payload["stereo"]
            sr = d.record.payload["sr"]
            raw_start_samp = int(d.record.metadata["raw_start_samp"])
            raw_end_samp = int(d.record.metadata["raw_end_samp"])
            raw_dur = (raw_end_samp - raw_start_samp) / sr

            if d.status == "quarantine":
                quarantined_sec += raw_dur
                # Preserve original stereo channels in quarantine so phase-inverted (R == -L)
                # or wide-harmony clips remain fully audible for human review.
                out_path = os.path.join(quarantine_dir, f"{d.record.record_id}.wav")
                _write_stereo_wav(out_path, seg, sr)
                d.output_path = out_path
            else:
                notes: List[str] = []
                side_ratio = d.record.features["side_mid_ratio"]
                suppress = self.side_suppress * (1.25 if side_ratio > 0.35 else 0.85)
                mono_clean = _stft_center_isolate_and_hpf(
                    seg, sr, side_suppress=suppress, hpf_hz=85.0
                )
                notes.append(f"STFT居中隔离(α={suppress:.2f}) + 85Hz高通")

                if self.trim_subslice_edges:
                    mono_clean, trim_info = trim_vocal_head_tail(
                        mono_clean,
                        sr,
                        win_sec=self.frame_win_sec,
                        hop_sec=self.frame_hop_sec,
                        rms_thresh_db=self.frame_rms_thresh_db,
                        sf_thresh=self.frame_sf_thresh,
                        hf4k_thresh=self.frame_hf4k_thresh,
                        min_slice_sec=min(1.5, self.min_slice_sec),
                        trim_pad_sec=self.trim_pad_sec,
                    )
                    head_samp = int(trim_info["trim_head_samp"])
                    tail_samp = int(trim_info["trim_tail_samp"])
                    trimmed_start_samp = raw_start_samp + head_samp
                    trimmed_end_samp = raw_start_samp + int(trim_info["kept_end_samp"])
                    trim_det_start_samp = raw_start_samp + int(trim_info["detected_start_samp"])
                    trim_det_end_samp = raw_start_samp + int(trim_info["detected_end_samp"])
                    head_t = round(head_samp / sr, 4)
                    tail_t = round(tail_samp / sr, 4)
                    d.record.metadata.update(
                        {
                            "trimmed": bool(trim_info["trimmed"]),
                            "trim_head_samp": head_samp,
                            "trim_tail_samp": tail_samp,
                            "trim_head_sec": head_t,
                            "trim_tail_sec": tail_t,
                            "trimmed_start_samp": trimmed_start_samp,
                            "trimmed_end_samp": trimmed_end_samp,
                            "trim_detected_start_samp": trim_det_start_samp,
                            "trim_detected_end_samp": trim_det_end_samp,
                            "actual_trim_pad_head_samp": max(0, trim_det_start_samp - trimmed_start_samp),
                            "actual_trim_pad_tail_samp": max(0, trimmed_end_samp - trim_det_end_samp),
                            "trimmed_start_sec": round(trimmed_start_samp / sr, 4),
                            "trimmed_end_sec": round(trimmed_end_samp / sr, 4),
                            "duration_sec": round(len(mono_clean) / sr, 4),
                        }
                    )
                    delta = (head_samp + tail_samp) / sr
                    if delta >= 0.02:
                        trimmed_count += 1
                        total_trimmed_sec += delta
                        notes.append(
                            f"无损记录头尾精裁(-{head_t:.2f}s/+{tail_t:.2f}s尾, 保护领{int(self.trim_pad_sec*1000)}ms)"
                        )

                kept_sec += len(mono_clean) / sr
                mono_norm, out_rms, out_peak = _normalize_and_limit(
                    mono_clean,
                    sr,
                    target_rms_db=self.target_rms_db,
                    peak_ceiling_db=self.peak_ceiling_db,
                    fade_sec=self.edge_fade_sec,
                )
                notes.append(f"响度统一({out_rms:.1f}dB / Peak {out_peak:.1f}dB)")
                out_rms_list.append(out_rms)
                out_peak_list.append(out_peak)

                out_path = os.path.join(clean_dir, f"{d.record.record_id}.wav")
                _write_mono_wav(out_path, mono_norm, sr)
                d.status = "repaired"
                d.repair_notes = notes
                d.output_path = out_path

            d.record.payload = None

        extra_out: Dict[str, Any] = {
            "target_sr": self.target_sr,
            "kept_duration_sec": round(kept_sec, 2),
            "kept_duration_min": round(kept_sec / 60.0, 2),
            "quarantined_duration_sec": round(quarantined_sec, 2),
            "trimmed_slice_count": trimmed_count,
            "total_trimmed_sec": round(total_trimmed_sec, 2),
            "output_mean_rms_db": round(float(np.mean(out_rms_list)), 2) if out_rms_list else None,
            "output_max_peak_db": round(float(np.max(out_peak_list)), 2) if out_peak_list else None,
            "cleaned_dir": clean_dir,
            "quarantine_dir": quarantine_dir,
        }
        if self._last_speaker_summary is not None:
            extra_out["speaker_filter"] = self._last_speaker_summary
        return extra_out
