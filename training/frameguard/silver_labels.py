"""
Pre-corruption vocal-activity silver label generation for FrameGuard v2.0.

Key design principles:
1. Activity labels are ALWAYS generated on the UNCORRUPTED studio-clean vocal
   BEFORE adding noise, clipping, rumble, interference, or dirty edge padding.
2. Silero VAD is strictly EXCLUDED from silver-label generation so Silero remains
   an unbiased, non-circular evaluation baseline.
3. Combines:
   - Clean high-SNR multi-cue acoustic envelope (sensitive to both voiced vowels
     and weak unvoiced fricatives/plosives /s/, /f/, /sh/, /t/, /k/ via >3 kHz
     energy + spectral flux), AND
   - Optional text-conditioned CTC Viterbi forced alignment (`wav2vec2-base-960h`
     on Colab GPU, zero MFA/Kaldi dependency!).
4. Boundary disagreement frames between cues receive `validity_mask = 0.0` so
   ambiguous transitions never corrupt supervised training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import math
import numpy as np

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    WAVLM_CONV_STRIDE,
    WAVLM_SR,
    canonical_num_frames,
    select_robust_mono_channel,
    wavlm_padding_for_frames,
)
from prismclean.frameguard.features import extract_physics_features, linear_resample_stereo


@dataclass(frozen=True)
class SilverActivityLabels:
    y_vocal: np.ndarray        # [T] float32 in {0.0, 1.0}
    m_vocal: np.ndarray        # [T] float32 in {0.0, 1.0} (0 = uncertain / ignored)
    source: str                # "clean_acoustic" | "ctc_plus_clean_acoustic"
    onset_frame: int
    offset_frame_exclusive: int


def generate_clean_acoustic_activity(
    clean_audio: np.ndarray,
    sr: int,
    *,
    active_rel_db: float = -36.0,
    abs_floor_db: float = -54.0,
    fricative_floor_db: float = -56.0,
    uncertain_boundary_frames: int = 1,
    min_gap_frames: int = 8,
) -> SilverActivityLabels:
    """
    Generate frame-level 50 Hz vocal activity on a clean studio-quality vocal clip
    (pre-corruption). Designed to retain weak unvoiced consonants (/s/, /f/, /t/, /k/)
    by combining broad RMS energy with high-band (>4 kHz) energy & spectral flux.

    Frames immediately adjacent to transitions (+/- uncertain_boundary_frames) or
    in the ambiguous energy zone between speech and silence are masked with
    m_vocal = 0.0 so the model is not penalized on human-ambiguous boundary ticks.
    """
    feats = extract_physics_features(clean_audio, sr)
    T = len(feats)
    if T == 0:
        return SilverActivityLabels(
            y_vocal=np.zeros(0, dtype=np.float32),
            m_vocal=np.zeros(0, dtype=np.float32),
            source="clean_acoustic",
            onset_frame=0,
            offset_frame_exclusive=0,
        )

    rms_db = feats[:, 1].astype(np.float64)       # max_ch_rms_db (anti-phase safe)
    high_air = feats[:, 13].astype(np.float64)    # 4-8 kHz ratio
    flux = feats[:, 16].astype(np.float64)        # spectral flux

    peak_db = float(np.percentile(rms_db, 98)) if T >= 5 else float(np.max(rms_db))
    speech_thresh = max(abs_floor_db, peak_db + active_rel_db)
    silence_thresh = speech_thresh - 8.0

    # Strong vocal frames (vowels, voiced consonants, loud fricatives)
    strong_vocal = rms_db >= speech_thresh
    # Weak unvoiced consonant cue (e.g. /s/, /f/, /t/, /k/): lower RMS but strong >4kHz or transient flux
    weak_consonant = (
        (rms_db >= max(fricative_floor_db, speech_thresh - 10.0))
        & ((high_air >= 0.25) | (flux >= 0.35))
    )
    raw_vocal = strong_vocal | weak_consonant
    clear_silence = (rms_db <= silence_thresh) & (~weak_consonant)

    # Close very short internal dips (< min_gap_frames, e.g. stop closures before plosives)
    closed_vocal = raw_vocal.copy()
    i = 0
    while i < T:
        if not closed_vocal[i]:
            j = i
            while j < T and not closed_vocal[j]:
                j += 1
            if i > 0 and j < T and (j - i) < min_gap_frames:
                closed_vocal[i:j] = True
            i = j
        else:
            i += 1

    y_vocal = closed_vocal.astype(np.float32)
    # Valid where clearly vocal or clearly silent; ambiguous grey zone gets m=0
    m_vocal = (closed_vocal | clear_silence).astype(np.float32)

    # Mask immediate transition edge frames as uncertain (m = 0)
    if uncertain_boundary_frames > 0 and T > 1:
        transitions = np.flatnonzero(closed_vocal[1:] != closed_vocal[:-1])
        for idx in transitions:
            lo = max(0, int(idx) + 1 - uncertain_boundary_frames)
            hi = min(T, int(idx) + 1 + uncertain_boundary_frames)
            m_vocal[lo:hi] = 0.0

    if np.any(closed_vocal):
        onset = int(np.argmax(closed_vocal))
        offset = T - int(np.argmax(closed_vocal[::-1]))
    else:
        onset, offset = 0, 0

    return SilverActivityLabels(
        y_vocal=y_vocal,
        m_vocal=m_vocal,
        source="clean_acoustic",
        onset_frame=onset,
        offset_frame_exclusive=offset,
    )


def viterbi_ctc_forced_align(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    blank_id: int = 0,
    non_speech_ids: Optional[Sequence[int]] = None,
) -> Optional[np.ndarray]:
    """
    Pure-NumPy Viterbi CTC forced aligner returning the aligned active-speech token
    mask [T] (bool) at the exact frame rate of `log_probs` [T, V], or None if the
    transcript is infeasible for T frames.

    Excludes both `blank_id` AND any `non_speech_ids` (such as Wav2Vec2 word
    delimiter `|`) from the returned vocal mask so inter-word silence pauses are
    not mislabeled as active speech!
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T, V = lp.shape
    tokens = [int(t) for t in token_ids if 0 <= int(t) < V and int(t) != blank_id]
    if T == 0 or len(tokens) == 0:
        return None

    # CTC feasibility check: need at least L + (# adjacent identical tokens) frames
    min_frames = len(tokens) + sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1])
    if T < min_frames:
        return None

    S = 2 * len(tokens) + 1
    states = np.full(S, blank_id, dtype=np.int32)
    states[1::2] = tokens

    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = lp[0, states[0]]
    if S > 1:
        dp[0, 1] = lp[0, states[1]]

    for t in range(1, T):
        prev = dp[t - 1]
        for s in range(S):
            best_score = prev[s]
            best_prev = s
            if s > 0 and prev[s - 1] > best_score:
                best_score = prev[s - 1]
                best_prev = s - 1
            if s > 1 and states[s] != blank_id and states[s] != states[s - 2]:
                if prev[s - 2] > best_score:
                    best_score = prev[s - 2]
                    best_prev = s - 2
            if best_score > neg_inf * 0.5:
                dp[t, s] = best_score + lp[t, states[s]]
                bp[t, s] = best_prev

    end_state = S - 1 if (S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2]) else S - 2
    if dp[T - 1, end_state] <= neg_inf * 0.5:
        return None

    path = np.zeros(T, dtype=np.int32)
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = states[cur]
        cur = int(bp[t, cur])

    non_speech = {int(blank_id)}
    if non_speech_ids:
        non_speech.update(int(x) for x in non_speech_ids)
    return np.array([int(tok) not in non_speech for tok in path], dtype=bool)


def fuse_ctc_and_acoustic_activity(
    ctc_nonblank_mask: np.ndarray,
    acoustic_labels: SilverActivityLabels,
    *,
    ctc_dilation_frames: int = 1,
) -> SilverActivityLabels:
    """
    Fuse CTC forced-aligned non-blank activity with clean pre-corruption acoustic
    activity into consensus silver labels (y_vocal, m_vocal).

    - Consensus vocal (both positive): y=1, m=1
    - Consensus silence (both negative): y=0, m=1
    - Disagreement: keeps conservative union in y_vocal (protects weak consonants
      that one cue caught), sets m_vocal = 0.0 so uncertain frames are ignored by BCE.
    """
    ctc = np.asarray(ctc_nonblank_mask, dtype=bool)
    T = len(acoustic_labels.y_vocal)
    if len(ctc) != T:
        raise ValueError(f"CTC mask length {len(ctc)} != acoustic frames {T}")
    if T == 0:
        return acoustic_labels

    # Dilate CTC token emissions slightly (CTC peaks are spiky at phoneme centers)
    if ctc_dilation_frames > 0:
        dil = ctc.copy()
        for shift in range(1, ctc_dilation_frames + 1):
            dil[shift:] |= ctc[:-shift]
            dil[:-shift] |= ctc[shift:]
        ctc_active = dil
    else:
        ctc_active = ctc

    ac_active = acoustic_labels.y_vocal >= 0.5
    agree_pos = ctc_active & ac_active
    agree_neg = (~ctc_active) & (~ac_active) & (acoustic_labels.m_vocal >= 0.5)

    y_out = (ctc_active | ac_active).astype(np.float32)
    m_out = (agree_pos | agree_neg).astype(np.float32)

    if np.any(y_out >= 0.5):
        onset = int(np.argmax(y_out >= 0.5))
        offset = T - int(np.argmax((y_out >= 0.5)[::-1]))
    else:
        onset, offset = 0, 0

    return SilverActivityLabels(
        y_vocal=y_out,
        m_vocal=m_out,
        source="ctc_plus_clean_acoustic",
        onset_frame=onset,
        offset_frame_exclusive=offset,
    )


class Wav2Vec2CTCAligner:
    """
    Lazy PyTorch/Transformers wrapper around `facebook/wav2vec2-base-960h` for
    generating aligned 50 Hz CTC silver labels on Colab GPU (zero MFA/Kaldi deps).
    """

    def __init__(
        self,
        model_id: str = "facebook/wav2vec2-base-960h",
        device: str = "cuda",
    ):
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self._model = Wav2Vec2ForCTC.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    def align(
        self,
        clean_audio: np.ndarray,
        sr: int,
        transcript: str,
    ) -> SilverActivityLabels:
        """Align clean waveform + text into consensus 50 Hz SilverActivityLabels."""
        import torch

        acoustic = generate_clean_acoustic_activity(clean_audio, sr)
        T = len(acoustic.y_vocal)
        clean_text = " ".join("".join(ch if (ch.isalpha() or ch in ("'", " ")) else " " for ch in transcript.upper()).split())
        if T == 0 or not clean_text:
            return acoustic

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        mono = select_robust_mono_channel(clean_audio).mono
        max_16k = (T - 1) * WAVLM_CONV_STRIDE + 400 - 40
        target_16k = min(max_16k, max(1, int(round(len(mono) * WAVLM_SR / sr))))
        mono_16k = linear_resample_stereo(mono, sr, WAVLM_SR, target_len=target_16k)[:, 0]
        # Match facebook/wav2vec2-base-960h preprocessor_config.json (do_normalize=True):
        # zero-mean, unit-variance normalization before padding/forwarding.
        mu = float(np.mean(mono_16k))
        var = float(np.var(mono_16k))
        mono_16k_norm = ((mono_16k - mu) / math.sqrt(var + 1e-7)).astype(np.float32)

        lpad, rpad = wavlm_padding_for_frames(len(mono_16k_norm), T)
        padded = np.pad(mono_16k_norm, (lpad, rpad), mode="constant").astype(np.float32)

        with torch.no_grad():
            inputs = torch.from_numpy(padded).unsqueeze(0).to(self.device)
            logits = self._model(inputs).logits[0]  # [T', V]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        # Trim/pad strictly to T if tokenizer/model differed by 0-1 edge ticks
        if log_probs.shape[0] > T:
            log_probs = log_probs[:T]
        elif log_probs.shape[0] < T:
            pad_rows = np.repeat(log_probs[-1:], T - log_probs.shape[0], axis=0)
            log_probs = np.concatenate([log_probs, pad_rows], axis=0)

        vocab = self._processor.tokenizer.get_vocab()
        blank_id = int(self._processor.tokenizer.pad_token_id or 0)
        word_delim = self._processor.tokenizer.word_delimiter_token or "|"
        delim_id = int(vocab[word_delim]) if word_delim in vocab else None
        token_ids: List[int] = []
        for ch in clean_text:
            tok = word_delim if ch == " " else ch
            if tok in vocab:
                token_ids.append(int(vocab[tok]))

        if not token_ids:
            return acoustic

        non_speech_ids = [delim_id] if delim_id is not None else []
        ctc_mask = viterbi_ctc_forced_align(
            log_probs, token_ids, blank_id=blank_id, non_speech_ids=non_speech_ids
        )
        if ctc_mask is None:
            return acoustic
        return fuse_ctc_and_acoustic_activity(ctc_mask, acoustic)
