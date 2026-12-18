"""
Optional pluggable speaker-consistency outlier filter for PrismClean OSS.

Design principles:
1. Zero mandatory heavy dependencies: ships with a transparent pure-NumPy
   liftered-MFCC timbre/channel consistency proxy ('mfcc'), plus lazy-imported
   optional neural backends ('resemblyzer', 'speechbrain') and a public registry
   for custom embedders.
2. No pseudoscience: the built-in 'mfcc' backend is explicitly labeled as an
   acoustic timbre & channel consistency proxy (NOT deep neural speaker
   verification), with full DSP parameters and known limitations persisted in
   manifest.json.
3. Fail fast, never silently degrade: requesting an uninstalled neural backend
   raises an actionable error before output creation; never silently falls back
   to 'mfcc' or implicitly downloads remote model weights.
4. Robust, bounded, order-invariant scoring: excludes already hard-flagged
   corrupted clips from centroid estimation, uses bounded-memory deterministic
   medoid + Cauchy IRLS + leave-one-out (LOO) scoring, abstains explicitly when
   eligible reference slices < min_ref_slices, and supports an explicit trusted
   reference clip (--speaker-ref).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


class SpeakerBackendUnavailableError(ImportError):
    """Raised when an optional neural speaker backend's Python package is not installed."""


class SpeakerBackendInitError(RuntimeError):
    """Raised when a speaker backend's weights are unavailable or model initialization fails."""


@dataclass
class EmbeddingResult:
    vector: Optional[np.ndarray]
    valid: bool
    reason: Optional[str] = None
    active_frames: int = 0
    total_frames: int = 0


@dataclass
class SpeakerScoreItem:
    similarity: Optional[float]
    is_outlier: bool
    embed_valid: bool
    embed_reason: Optional[str] = None
    active_frames: int = 0
    total_frames: int = 0
    used_for_centroid: bool = False


@dataclass
class SpeakerConsistencyResult:
    status: str  # "applied" | "abstained"
    backend: str
    is_neural_verification: bool
    centroid_source: str  # "dataset_medoid_irls_loo" | "reference_file" | "none"
    min_sim: float
    eligible_count: int
    valid_embed_count: int
    outlier_count: int
    abstain_reason: Optional[str]
    items: List[SpeakerScoreItem]
    centroid: Optional[np.ndarray] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class SpeakerEmbedder(ABC):
    """Abstract interface for pluggable speaker/timbre embedding backends."""

    name: str = "custom"
    default_min_sim: float = 0.75
    is_neural_verification: bool = False

    def prepare(self) -> None:
        """
        Validate dependencies/weights eagerly BEFORE pipeline output creation.
        Override in optional neural backends to fail fast without side effects.
        """
        return None

    @abstractmethod
    def embed(self, mono: np.ndarray, sr: int) -> EmbeddingResult:
        """Compute an L2-normalized 1D float64 embedding from mono float audio."""

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "is_neural_verification": self.is_neural_verification,
            "default_min_sim": self.default_min_sim,
            "limitations": [],
        }


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin_hz: float,
    fmax_hz: float,
) -> np.ndarray:
    nyq = 0.5 * sr
    f_hi = min(fmax_hz, nyq * 0.98)
    f_lo = min(fmin_hz, f_hi * 0.5)
    mel_pts = np.linspace(
        float(_hz_to_mel(np.array([f_lo]))[0]),
        float(_hz_to_mel(np.array([f_hi]))[0]),
        n_mels + 2,
    )
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float64)

    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if f_center <= f_left or f_right <= f_center:
            continue
        up = (fft_freqs - f_left) / (f_center - f_left)
        down = (f_right - fft_freqs) / (f_right - f_center)
        tri = np.maximum(0.0, np.minimum(up, down))
        area = float(np.sum(tri))
        if area > 1e-12:
            fb[m] = tri / area
    return fb


def _dct_ii_ortho_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    """Orthonormal DCT-II basis matrix of shape [n_mfcc, n_mels]."""
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels))
    scale = np.full((n_mfcc, 1), math.sqrt(2.0 / n_mels), dtype=np.float64)
    scale[0, 0] = math.sqrt(1.0 / n_mels)
    return basis * scale


class MfccTimbreEmbedder(SpeakerEmbedder):
    """
    Zero-dependency pure-NumPy liftered MFCC acoustic timbre/channel consistency proxy.

    NOT a deep neural speaker-verification model. Computes liftered MFCC C1..C{n_mfcc-1}
    over energy-active frames after DC removal and unit-RMS normalization, pooling
    mean and scaled standard deviation into an L2-normalized descriptor.
    """

    name = "mfcc"
    default_min_sim = 0.78
    is_neural_verification = False

    def __init__(
        self,
        *,
        frame_win_sec: float = 0.025,
        frame_hop_sec: float = 0.010,
        n_mels: int = 40,
        fmin_hz: float = 80.0,
        fmax_hz: float = 7600.0,
        log_floor: float = 1e-10,
        n_mfcc: int = 20,
        drop_c0: bool = True,
        lifter_q: float = 22.0,
        pre_emphasis: float = 0.97,
        activity_rel_db: float = 25.0,
        activity_abs_db: float = -45.0,
        min_active_frames: int = 15,
        std_weight: float = 0.5,
        min_signal_rms: float = 1e-5,
    ):
        self.frame_win_sec = float(frame_win_sec)
        self.frame_hop_sec = float(frame_hop_sec)
        self.n_mels = int(n_mels)
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.log_floor = float(log_floor)
        self.n_mfcc = int(n_mfcc)
        self.drop_c0 = bool(drop_c0)
        self.lifter_q = float(lifter_q)
        self.pre_emphasis = float(pre_emphasis)
        self.activity_rel_db = float(activity_rel_db)
        self.activity_abs_db = float(activity_abs_db)
        self.min_active_frames = int(min_active_frames)
        self.std_weight = float(std_weight)
        self.min_signal_rms = float(min_signal_rms)
        self._fb_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._dct_mat = _dct_ii_ortho_matrix(self.n_mfcc, self.n_mels)

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "role": "Acoustic timbre/channel consistency proxy (NOT neural speaker verification)",
            "is_neural_verification": self.is_neural_verification,
            "default_min_sim": self.default_min_sim,
            "dsp_params": {
                "frame_win_sec": self.frame_win_sec,
                "frame_hop_sec": self.frame_hop_sec,
                "n_mels": self.n_mels,
                "fmin_hz": self.fmin_hz,
                "fmax_hz": self.fmax_hz,
                "log_floor": self.log_floor,
                "n_mfcc": self.n_mfcc,
                "drop_c0": self.drop_c0,
                "dct_norm": "ortho",
                "lifter_q": self.lifter_q,
                "pre_emphasis": self.pre_emphasis,
                "activity_rel_db": self.activity_rel_db,
                "activity_abs_db": self.activity_abs_db,
                "min_active_frames": self.min_active_frames,
                "std_weight": self.std_weight,
                "min_signal_rms": self.min_signal_rms,
            },
            "limitations": [
                "Pure-NumPy MFCC statistics are a timbre/channel consistency proxy, NOT verified neural speaker identity.",
                "Microphone/EQ/room-reverb differences on the same speaker can shift MFCCs more than speaker changes.",
                "Energy-based frame selection isolates active segments and does NOT establish voicing/pitch.",
                "Unit-RMS pre-normalization and C0 removal reduce direct loudness sensitivity but do not guarantee strict gain invariance under noise-floor or quantization shifts.",
                "Two distinct speakers with similar vocal tract timbre may remain above threshold; use a neural backend (e.g. resemblyzer/speechbrain) when high-precision speaker verification is needed.",
            ],
        }

    def embed(self, mono: np.ndarray, sr: int) -> EmbeddingResult:
        if sr <= 0:
            return EmbeddingResult(None, valid=False, reason=f"invalid_sample_rate ({sr})")

        y = np.asarray(mono, dtype=np.float64).reshape(-1)
        if y.size == 0:
            return EmbeddingResult(None, valid=False, reason="empty_signal")
        if not np.all(np.isfinite(y)):
            return EmbeddingResult(None, valid=False, reason="non_finite_samples")

        y = y - float(np.mean(y))
        rms = float(np.sqrt(np.mean(y ** 2)))
        if not math.isfinite(rms) or rms < self.min_signal_rms:
            return EmbeddingResult(None, valid=False, reason="silent_or_near_zero_signal")

        win = max(64, int(round(sr * self.frame_win_sec)))
        hop = max(16, int(round(sr * self.frame_hop_sec)))
        if len(y) < win:
            return EmbeddingResult(
                None,
                valid=False,
                reason=f"signal_shorter_than_window ({len(y)} < {win})",
            )

        # Normalize to unit RMS to reduce direct amplitude sensitivity before framing
        y_norm = y / rms

        # Frame-level activity detection (energy-based, NOT voicing detection)
        nf = 1 + (len(y_norm) - win) // hop
        stride = y_norm.strides[0]
        raw_frames = np.lib.stride_tricks.as_strided(
            y_norm, shape=(nf, win), strides=(hop * stride, stride)
        )
        frame_rms = np.sqrt(np.mean(raw_frames ** 2, axis=1))
        frame_db = 20.0 * np.log10(frame_rms + 1e-12)
        peak_db = float(np.max(frame_db))
        active_thresh = max(peak_db - self.activity_rel_db, self.activity_abs_db)
        active_mask = frame_db >= active_thresh
        n_active = int(np.sum(active_mask))
        if n_active < self.min_active_frames:
            return EmbeddingResult(
                None,
                valid=False,
                reason=f"insufficient_active_frames ({n_active} < {self.min_active_frames})",
                active_frames=n_active,
                total_frames=nf,
            )

        # Apply pre-emphasis before spectral extraction
        y_pre = np.empty_like(y_norm)
        y_pre[0] = y_norm[0]
        y_pre[1:] = y_norm[1:] - self.pre_emphasis * y_norm[:-1]

        pre_frames = np.lib.stride_tricks.as_strided(
            y_pre, shape=(nf, win), strides=(hop * stride, stride)
        )[active_mask]

        n_fft = 1
        while n_fft < win:
            n_fft <<= 1

        fb_key = (sr, n_fft)
        fb = self._fb_cache.get(fb_key)
        if fb is None:
            fb = _build_mel_filterbank(sr, n_fft, self.n_mels, self.fmin_hz, self.fmax_hz)
            self._fb_cache[fb_key] = fb

        hann = np.hanning(win)
        spec_pow = (np.abs(np.fft.rfft(pre_frames * hann[None, :], n=n_fft, axis=1)) ** 2) / n_fft
        mel_e = spec_pow @ fb.T
        log_mel = np.log(np.maximum(mel_e, self.log_floor))
        mfcc = log_mel @ self._dct_mat.T  # [n_active, n_mfcc]

        if self.drop_c0 and mfcc.shape[1] > 1:
            mfcc = mfcc[:, 1:]
            coeff_idx = np.arange(1, mfcc.shape[1] + 1, dtype=np.float64)
        else:
            coeff_idx = np.arange(0, mfcc.shape[1], dtype=np.float64)

        if self.lifter_q > 0.0:
            lifter = 1.0 + 0.5 * self.lifter_q * np.sin(math.pi * coeff_idx / self.lifter_q)
            mfcc = mfcc * lifter[None, :]

        mean_vec = np.mean(mfcc, axis=0)
        std_vec = np.std(mfcc, axis=0) * self.std_weight
        desc = np.concatenate([mean_vec, std_vec], axis=0)

        if not np.all(np.isfinite(desc)):
            return EmbeddingResult(
                None,
                valid=False,
                reason="non_finite_embedding",
                active_frames=n_active,
                total_frames=nf,
            )

        norm = float(np.linalg.norm(desc))
        if not math.isfinite(norm) or norm < 1e-12:
            return EmbeddingResult(
                None,
                valid=False,
                reason="zero_norm_embedding",
                active_frames=n_active,
                total_frames=nf,
            )

        return EmbeddingResult(
            vector=(desc / norm).astype(np.float64),
            valid=True,
            reason=None,
            active_frames=n_active,
            total_frames=nf,
        )


class ResemblyzerEmbedder(SpeakerEmbedder):
    """
    Optional neural speaker embedding backend wrapping `resemblyzer.VoiceEncoder`.
    Lazy-imported: never required for base install, never falls back silently.
    """

    name = "resemblyzer"
    default_min_sim = 0.68
    is_neural_verification = True

    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.weights_path = weights_path
        self.device = device
        self._encoder: Any = None
        self._preprocess_wav: Any = None

    def prepare(self) -> None:
        if self._encoder is not None:
            return
        try:
            import resemblyzer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SpeakerBackendUnavailableError(
                "Speaker backend 'resemblyzer' requires the optional 'resemblyzer' package "
                "(and its PyTorch dependency). Install with `pip install resemblyzer` or use "
                "--speaker-backend mfcc."
            ) from exc

        if self.weights_path is not None and not os.path.isfile(self.weights_path):
            raise SpeakerBackendInitError(
                f"Resemblyzer weights file not found: {self.weights_path}"
            )
        try:
            kwargs: Dict[str, Any] = {}
            if self.weights_path is not None:
                kwargs["weights_fpath"] = self.weights_path
            if self.device is not None:
                kwargs["device"] = self.device
            self._encoder = resemblyzer.VoiceEncoder(**kwargs)
            self._preprocess_wav = resemblyzer.preprocess_wav
        except Exception as exc:
            raise SpeakerBackendInitError(
                f"Failed to initialize Resemblyzer VoiceEncoder: {exc}"
            ) from exc

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "role": "Neural d-vector speaker embedding (Resemblyzer GE2E)",
            "is_neural_verification": True,
            "default_min_sim": self.default_min_sim,
            "weights_path": self.weights_path,
            "limitations": [
                "GE2E d-vectors are trained primarily on speech; extreme singing styles may exhibit higher intra-speaker spread.",
            ],
        }

    def embed(self, mono: np.ndarray, sr: int) -> EmbeddingResult:
        self.prepare()
        y = np.asarray(mono, dtype=np.float32).reshape(-1)
        if y.size == 0 or not np.all(np.isfinite(y)):
            return EmbeddingResult(None, valid=False, reason="empty_or_non_finite_signal")
        if float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) < 1e-5:
            return EmbeddingResult(None, valid=False, reason="silent_or_near_zero_signal")
        try:
            wav = self._preprocess_wav(y, source_sr=sr)
            if len(wav) < 1600:
                return EmbeddingResult(None, valid=False, reason="insufficient_active_audio")
            vec = np.asarray(self._encoder.embed_utterance(wav), dtype=np.float64).reshape(-1)
        except Exception as exc:
            return EmbeddingResult(None, valid=False, reason=f"resemblyzer_embed_error: {exc}")

        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return EmbeddingResult(None, valid=False, reason="non_finite_embedding")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return EmbeddingResult(None, valid=False, reason="zero_norm_embedding")
        return EmbeddingResult(vector=vec / norm, valid=True)


class SpeechBrainEmbedder(SpeakerEmbedder):
    """
    Optional neural ECAPA-TDNN speaker embedding backend via `speechbrain`.
    Requires an explicit local model directory (`model_dir`) so PrismClean never
    triggers unexpected implicit downloads during CLI runs.
    """

    name = "speechbrain"
    default_min_sim = 0.55
    is_neural_verification = True

    def __init__(self, model_dir: Optional[str] = None, device: str = "cpu"):
        self.model_dir = model_dir
        self.device = device
        self._classifier: Any = None
        self._torch: Any = None

    def prepare(self) -> None:
        if self._classifier is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SpeakerBackendUnavailableError(
                "Speaker backend 'speechbrain' requires optional packages 'torch' and 'speechbrain'. "
                "Install them in your environment or use --speaker-backend mfcc."
            ) from exc

        if not self.model_dir or not os.path.isdir(self.model_dir):
            raise SpeakerBackendInitError(
                "Speaker backend 'speechbrain' requires an existing local model directory "
                "via --speaker-model-dir (PrismClean disables implicit remote weight downloads)."
            )
        try:
            self._torch = torch
            self._classifier = EncoderClassifier.from_hparams(
                source=self.model_dir,
                savedir=self.model_dir,
                run_opts={"device": self.device},
            )
        except Exception as exc:
            raise SpeakerBackendInitError(
                f"Failed to load SpeechBrain speaker encoder from {self.model_dir}: {exc}"
            ) from exc

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "role": "Neural speaker embedding (SpeechBrain local EncoderClassifier)",
            "is_neural_verification": True,
            "default_min_sim": self.default_min_sim,
            "model_dir": self.model_dir,
            "limitations": [
                "Requires local pre-downloaded model weights; no implicit network download is performed.",
            ],
        }

    def embed(self, mono: np.ndarray, sr: int) -> EmbeddingResult:
        self.prepare()
        y = np.asarray(mono, dtype=np.float32).reshape(-1)
        if y.size == 0 or not np.all(np.isfinite(y)):
            return EmbeddingResult(None, valid=False, reason="empty_or_non_finite_signal")
        if float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) < 1e-5:
            return EmbeddingResult(None, valid=False, reason="silent_or_near_zero_signal")
        try:
            tensor = self._torch.from_numpy(y).unsqueeze(0)
            with self._torch.no_grad():
                out = self._classifier.encode_batch(tensor)
            vec = out.squeeze().detach().cpu().numpy().astype(np.float64).reshape(-1)
        except Exception as exc:
            return EmbeddingResult(None, valid=False, reason=f"speechbrain_embed_error: {exc}")

        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return EmbeddingResult(None, valid=False, reason="non_finite_embedding")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return EmbeddingResult(None, valid=False, reason="zero_norm_embedding")
        return EmbeddingResult(vector=vec / norm, valid=True)


class CallableSpeakerEmbedder(SpeakerEmbedder):
    """Adapter wrapping a user-supplied `(mono, sr) -> np.ndarray | EmbeddingResult` callable."""

    def __init__(
        self,
        fn: Callable[[np.ndarray, int], Any],
        *,
        name: str = "custom",
        default_min_sim: float = 0.75,
        is_neural_verification: bool = False,
        limitations: Optional[List[str]] = None,
    ):
        self._fn = fn
        self.name = name
        self.default_min_sim = float(default_min_sim)
        self.is_neural_verification = bool(is_neural_verification)
        self._limitations = list(limitations or [])

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "is_neural_verification": self.is_neural_verification,
            "default_min_sim": self.default_min_sim,
            "limitations": self._limitations,
        }

    def embed(self, mono: np.ndarray, sr: int) -> EmbeddingResult:
        res = self._fn(mono, sr)
        if isinstance(res, EmbeddingResult):
            return res
        if res is None:
            return EmbeddingResult(None, valid=False, reason="callable_returned_none")
        vec = np.asarray(res, dtype=np.float64).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return EmbeddingResult(None, valid=False, reason="non_finite_embedding")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return EmbeddingResult(None, valid=False, reason="zero_norm_embedding")
        return EmbeddingResult(vector=vec / norm, valid=True)


_SPEAKER_REGISTRY: Dict[str, Callable[..., SpeakerEmbedder]] = {
    "mfcc": MfccTimbreEmbedder,
    "resemblyzer": ResemblyzerEmbedder,
    "speechbrain": SpeechBrainEmbedder,
}


def register_speaker_backend(name: str, factory: Callable[..., SpeakerEmbedder]) -> None:
    key = name.strip().lower()
    if not key or key == "none":
        raise ValueError(f"Invalid speaker backend name: {name!r}")
    _SPEAKER_REGISTRY[key] = factory


def list_speaker_backends() -> List[str]:
    return sorted(_SPEAKER_REGISTRY.keys())


def create_speaker_embedder(
    backend: str,
    *,
    model_dir: Optional[str] = None,
) -> SpeakerEmbedder:
    key = backend.strip().lower()
    if key not in _SPEAKER_REGISTRY:
        raise ValueError(
            f"Unknown speaker backend {backend!r}. Available: {', '.join(list_speaker_backends())}"
        )
    factory = _SPEAKER_REGISTRY[key]
    if key == "speechbrain":
        return factory(model_dir=model_dir)
    if key == "resemblyzer" and model_dir is not None:
        return factory(weights_path=model_dir)
    return factory()


def _content_order_indices(V: np.ndarray) -> np.ndarray:
    """
    Deterministic, input-permutation-invariant ordering of unit embedding rows.
    Quantizes components to 1e-9 so floating-point noise does not flip ties randomly.
    """
    n, d = V.shape
    k = min(d, 8)
    quant = np.round(V[:, :k] * 1e9).astype(np.int64)
    keys = [tuple(quant[i].tolist()) for i in range(n)]
    return np.array(sorted(range(n), key=lambda idx: keys[idx]), dtype=np.int64)


def _deterministic_medoid(
    V: np.ndarray,
    *,
    max_candidates: int = 512,
    block_size: int = 256,
) -> np.ndarray:
    """
    Find the medoid (embedding maximizing median cosine similarity to the population)
    with bounded O(block_size * max_candidates) memory and permutation invariance.
    """
    n = V.shape[0]
    if n == 1:
        return V[0].copy()

    # Reorder canonically by content so subsampling & tie-breaking are order-invariant
    canon_order = _content_order_indices(V)
    V_canon = V[canon_order]

    if n <= max_candidates:
        cand = V_canon
    else:
        idx = np.linspace(0, n - 1, max_candidates, dtype=np.int64)
        cand = V_canon[idx]

    # Reference evaluation pool (bounded to 4 * max_candidates for fast exact-ish median)
    max_eval = max_candidates * 4
    if n <= max_eval:
        eval_pool = V_canon
    else:
        eval_idx = np.linspace(0, n - 1, max_eval, dtype=np.int64)
        eval_pool = V_canon[eval_idx]

    n_cand = cand.shape[0]
    best_idx = 0
    best_med = -2.0
    best_mean = -2.0

    for start in range(0, n_cand, block_size):
        end = min(n_cand, start + block_size)
        # Shape: [chunk, n_eval] — strictly bounded memory
        sims = cand[start:end] @ eval_pool.T
        meds = np.median(sims, axis=1)
        means = np.mean(sims, axis=1)
        for offset in range(end - start):
            m = float(meds[offset])
            avg = float(means[offset])
            if (m > best_med + 1e-12) or (abs(m - best_med) <= 1e-12 and avg > best_mean + 1e-12):
                best_med = m
                best_mean = avg
                best_idx = start + offset

    return cand[best_idx].copy()


def _cauchy_irls_centroid(
    V: np.ndarray,
    *,
    irls_iters: int = 5,
    max_candidates: int = 512,
    block_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute robust unit centroid via deterministic medoid + Cauchy IRLS.
    Returns (unit_centroid, weights, unnormalized_weighted_sum).
    """
    c = _deterministic_medoid(V, max_candidates=max_candidates, block_size=block_size)
    w = np.ones(V.shape[0], dtype=np.float64)
    weighted_sum = np.sum(V, axis=0)

    for _ in range(max(1, irls_iters)):
        sims = np.clip(V @ c, -1.0, 1.0)
        dists = np.maximum(0.0, 1.0 - sims)
        med = float(np.median(dists))
        mad = float(np.median(np.abs(dists - med)))
        scale = max(med + 1.4826 * mad, 1e-4)
        w = 1.0 / (1.0 + (dists / (2.0 * scale)) ** 2)
        w_sum = w @ V
        norm = float(np.linalg.norm(w_sum))
        if not math.isfinite(norm) or norm < 1e-12:
            break
        weighted_sum = w_sum
        c_new = w_sum / norm
        if float(np.linalg.norm(c_new - c)) < 1e-7:
            c = c_new
            break
        c = c_new

    return c, w, weighted_sum


def validate_min_sim(min_sim: float) -> float:
    if isinstance(min_sim, bool) or not math.isfinite(float(min_sim)) or not (-1.0 <= float(min_sim) <= 1.0):
        raise ValueError(f"speaker_min_sim must be a finite number in [-1.0, 1.0], got {min_sim!r}")
    return float(min_sim)


def score_speaker_consistency(
    embeddings: List[EmbeddingResult],
    eligible_mask: List[bool],
    *,
    backend_name: str,
    is_neural_verification: bool,
    min_sim: float,
    reference_embedding: Optional[EmbeddingResult] = None,
    min_ref_slices: int = 3,
    irls_iters: int = 5,
    medoid_max_candidates: int = 512,
    block_size: int = 256,
    exact_loo_limit: int = 32,
) -> SpeakerConsistencyResult:
    """
    Score slices for speaker/timbre consistency using either an explicit reference
    embedding or a robust leave-one-out dataset centroid (medoid + Cauchy IRLS).

    Decision rule (strictly documented):
      is_outlier = (similarity < min_sim)
    Invalid/degenerate embeddings receive similarity=None and is_outlier=False
    (never fabricated as 0.0 or 1.0).
    """
    min_sim = validate_min_sim(min_sim)
    if isinstance(min_ref_slices, bool) or not isinstance(min_ref_slices, int) or min_ref_slices < 2:
        raise ValueError(f"min_ref_slices must be an integer >= 2, got {min_ref_slices!r}")
    if len(embeddings) != len(eligible_mask):
        raise ValueError("embeddings and eligible_mask must have the same length.")

    n = len(embeddings)
    valid_embed_count = sum(1 for e in embeddings if e.valid and e.vector is not None)

    # Validate embedding dimensions match across valid embeddings
    expected_dim: Optional[int] = None
    if reference_embedding is not None:
        if not reference_embedding.valid or reference_embedding.vector is None:
            raise ValueError(
                f"Explicit speaker reference failed embedding extraction: {reference_embedding.reason}"
            )
        expected_dim = int(reference_embedding.vector.shape[0])

    for e in embeddings:
        if e.valid and e.vector is not None:
            dim = int(e.vector.shape[0])
            if expected_dim is None:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(f"Inconsistent embedding dimensions: expected {expected_dim}, got {dim}")

    # Mode 1: Explicit trusted reference audio
    if reference_embedding is not None:
        assert reference_embedding.vector is not None
        ref_vec = reference_embedding.vector
        items: List[SpeakerScoreItem] = []
        outlier_count = 0
        for e in embeddings:
            if not e.valid or e.vector is None:
                items.append(
                    SpeakerScoreItem(
                        similarity=None,
                        is_outlier=False,
                        embed_valid=False,
                        embed_reason=e.reason,
                        active_frames=e.active_frames,
                        total_frames=e.total_frames,
                        used_for_centroid=False,
                    )
                )
            else:
                sim = float(np.clip(np.dot(e.vector, ref_vec), -1.0, 1.0))
                is_out = bool(sim < min_sim)
                if is_out:
                    outlier_count += 1
                items.append(
                    SpeakerScoreItem(
                        similarity=sim,
                        is_outlier=is_out,
                        embed_valid=True,
                        embed_reason=None,
                        active_frames=e.active_frames,
                        total_frames=e.total_frames,
                        used_for_centroid=False,
                    )
                )
        return SpeakerConsistencyResult(
            status="applied",
            backend=backend_name,
            is_neural_verification=is_neural_verification,
            centroid_source="reference_file",
            min_sim=min_sim,
            eligible_count=sum(1 for i in range(n) if eligible_mask[i] and embeddings[i].valid),
            valid_embed_count=valid_embed_count,
            outlier_count=outlier_count,
            abstain_reason=None,
            items=items,
            centroid=ref_vec.copy(),
            extra={
                "scoring_mode": "explicit_reference",
                "threshold_rule": "cosine_similarity < min_sim",
            },
        )

    # Mode 2: Dataset-derived centroid (requires >= min_ref_slices eligible valid embeddings)
    eligible_indices = [
        i for i in range(n) if eligible_mask[i] and embeddings[i].valid and embeddings[i].vector is not None
    ]
    if len(eligible_indices) < min_ref_slices:
        abstain_reason = (
            f"insufficient_eligible_slices ({len(eligible_indices)} < {min_ref_slices}); "
            "provide --speaker-ref or more acoustically clean slices."
        )
        items = [
            SpeakerScoreItem(
                similarity=None,
                is_outlier=False,
                embed_valid=bool(e.valid and e.vector is not None),
                embed_reason=e.reason,
                active_frames=e.active_frames,
                total_frames=e.total_frames,
                used_for_centroid=False,
            )
            for e in embeddings
        ]
        return SpeakerConsistencyResult(
            status="abstained",
            backend=backend_name,
            is_neural_verification=is_neural_verification,
            centroid_source="none",
            min_sim=min_sim,
            eligible_count=len(eligible_indices),
            valid_embed_count=valid_embed_count,
            outlier_count=0,
            abstain_reason=abstain_reason,
            items=items,
            centroid=None,
            extra={
                "min_ref_slices": min_ref_slices,
                "threshold_rule": "cosine_similarity < min_sim",
            },
        )

    V_elig = np.vstack([embeddings[i].vector for i in eligible_indices])  # type: ignore[arg-type]
    full_centroid, irls_weights, weighted_sum = _cauchy_irls_centroid(
        V_elig,
        irls_iters=irls_iters,
        max_candidates=medoid_max_candidates,
        block_size=block_size,
    )

    elig_pos_map = {rec_idx: pos for pos, rec_idx in enumerate(eligible_indices)}
    use_exact_loo = len(eligible_indices) <= exact_loo_limit

    items = []
    outlier_count = 0
    for i, e in enumerate(embeddings):
        if not e.valid or e.vector is None:
            items.append(
                SpeakerScoreItem(
                    similarity=None,
                    is_outlier=False,
                    embed_valid=False,
                    embed_reason=e.reason,
                    active_frames=e.active_frames,
                    total_frames=e.total_frames,
                    used_for_centroid=False,
                )
            )
            continue

        pos = elig_pos_map.get(i)
        if pos is None:
            # Record did not participate in centroid (e.g., already acoustically hard-flagged)
            ref_c = full_centroid
            used_for_centroid = False
        else:
            used_for_centroid = True
            if use_exact_loo:
                V_loo = np.delete(V_elig, pos, axis=0)
                ref_c, _, _ = _cauchy_irls_centroid(
                    V_loo,
                    irls_iters=irls_iters,
                    max_candidates=medoid_max_candidates,
                    block_size=block_size,
                )
            else:
                loo_sum = weighted_sum - irls_weights[pos] * V_elig[pos]
                loo_norm = float(np.linalg.norm(loo_sum))
                if math.isfinite(loo_norm) and loo_norm >= 1e-12:
                    ref_c = loo_sum / loo_norm
                else:
                    ref_c = full_centroid

        sim = float(np.clip(np.dot(e.vector, ref_c), -1.0, 1.0))
        is_out = bool(sim < min_sim)
        if is_out:
            outlier_count += 1
        items.append(
            SpeakerScoreItem(
                similarity=sim,
                is_outlier=is_out,
                embed_valid=True,
                embed_reason=None,
                active_frames=e.active_frames,
                total_frames=e.total_frames,
                used_for_centroid=used_for_centroid,
            )
        )

    return SpeakerConsistencyResult(
        status="applied",
        backend=backend_name,
        is_neural_verification=is_neural_verification,
        centroid_source="dataset_medoid_irls_loo",
        min_sim=min_sim,
        eligible_count=len(eligible_indices),
        valid_embed_count=valid_embed_count,
        outlier_count=outlier_count,
        abstain_reason=None,
        items=items,
        centroid=full_centroid,
        extra={
            "scoring_mode": "exact_loo_irls" if use_exact_loo else "weighted_loo_irls",
            "dominant_population_assumption": (
                "Dataset centroid assumes the target speaker forms the strict majority (>50%) "
                "of acoustically clean slices. For mixed/multi-speaker folders, supply --speaker-ref."
            ),
            "min_ref_slices": min_ref_slices,
            "irls_iters": irls_iters,
            "medoid_max_candidates": medoid_max_candidates,
            "block_size": block_size,
            "threshold_rule": "cosine_similarity < min_sim",
        },
    )
