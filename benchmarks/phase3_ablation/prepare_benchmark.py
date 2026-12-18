#!/usr/bin/env python3
"""
Phase 3 Open-Licensed Ablation Dataset Builder (LibriTTS-R, CC BY 4.0).

Builds a strictly chapter-disjoint, speaker-disjoint, equal-size benchmark split
from an open-licensed LibriTTS-R directory (<speaker>/<chapter>/<utt>.wav + .normalized.txt):
  - Disjoint speaker sets: target_speaker, impostor_speakers, source_speakers.
  - Strictly chapter-disjoint target partitions (unless --allow-same-chapter-split):
      * train chapters -> train_clean (size N)
      * held-out chapters -> speaker_ref (1), vc_prompt (1), eval_target_refs (M)
  - Unconfounded equal-size pools (len(oracle_full_clean) == len(dirty_raw) == N):
      * oracle_full_clean   : all N clean target utterances (total-corruption ceiling)
      * oracle_perfect_gate : the exact (N - K) uncorrupted clean target utterances
                              present inside dirty_raw (perfect-cleaner ceiling)
      * dirty_raw           : N files total (replaces K slots of train_clean with
                              acoustic defects + real impostors; exact same N!)
  - Ground-truth edge-padding coordinates on `clean_dirty_edges`:
      * Records exact injected head/tail sample counts and exact original-clip
        bounds [orig_clip_start_samp, orig_clip_end_samp) without any heuristic
        energy threshold fabrication.

Zero heavy dependencies: Python stdlib + NumPy only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


BENCHMARK_SCHEMA_VERSION = 2
LIBRITTS_R_DEV_CLEAN_URL = "https://www.openslr.org/resources/141/dev_clean.tar.gz"
LIBRITTS_R_LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
LIBRITTS_R_CITATION = (
    'Yuma Koizumi et al., "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus," '
    "Interspeech 2023 (OpenSLR SLR141)."
)


@dataclass
class UtteranceInfo:
    utt_id: str
    speaker_id: str
    chapter_id: str
    wav_path: str
    transcript: str
    sample_rate: int
    nframes: int
    duration_sec: float


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_wav_mono_float(path: str) -> Tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        nch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sw} in {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if nch > 1:
        pcm = np.mean(pcm.reshape(-1, nch), axis=1)
    return pcm, sr


def _write_wav_pcm16(path: str, data: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.asarray(data, dtype=np.float64)
    nch = 1 if arr.ndim == 1 else arr.shape[1]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def discover_libritts_r(
    corpus_root: str,
    *,
    min_dur_sec: float = 2.5,
    max_dur_sec: float = 8.5,
) -> Dict[str, List[UtteranceInfo]]:
    """
    Scan a LibriTTS-R split directory (<root>/<speaker>/<chapter>/<utt>.wav + .normalized.txt)
    and return eligible utterances grouped by speaker_id (sorted deterministically).
    """
    root = Path(corpus_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LibriTTS-R corpus directory not found: {root}")

    if (root / "dev-clean").is_dir():
        root = root / "dev-clean"
    elif (root / "LibriTTS_R" / "dev-clean").is_dir():
        root = root / "LibriTTS_R" / "dev-clean"

    by_speaker: Dict[str, List[UtteranceInfo]] = defaultdict(list)
    for wav_file in sorted(root.rglob("*.wav")):
        rel = wav_file.relative_to(root)
        if len(rel.parts) < 3:
            continue
        speaker_id = rel.parts[0]
        chapter_id = rel.parts[1]
        utt_id = wav_file.stem

        txt_path = wav_file.with_suffix(".normalized.txt")
        if not txt_path.is_file():
            txt_path = wav_file.with_suffix(".original.txt")
        if not txt_path.is_file():
            continue
        transcript = txt_path.read_text(encoding="utf-8").strip()
        if not transcript or "\n" in transcript:
            continue

        try:
            with wave.open(str(wav_file), "rb") as w:
                sr = w.getframerate()
                nframes = w.getnframes()
                sw = w.getsampwidth()
        except Exception:
            continue
        if sw != 2 or sr <= 0 or nframes <= 0:
            continue
        dur = nframes / float(sr)
        if not (min_dur_sec <= dur <= max_dur_sec):
            continue

        by_speaker[speaker_id].append(
            UtteranceInfo(
                utt_id=utt_id,
                speaker_id=speaker_id,
                chapter_id=chapter_id,
                wav_path=str(wav_file),
                transcript=transcript,
                sample_rate=sr,
                nframes=nframes,
                duration_sec=round(dur, 4),
            )
        )

    return dict(sorted(by_speaker.items()))


def _find_chapter_disjoint_split(
    utts: Sequence[UtteranceInfo],
    train_needed: int,
    heldout_needed: int,
) -> Optional[Tuple[List[str], List[str]]]:
    """
    Find a deterministic chapter-disjoint partition (train_chapters, heldout_chapters)
    such that sum(train) >= train_needed and sum(heldout) >= heldout_needed.
    """
    by_chap: Dict[str, int] = defaultdict(int)
    for u in utts:
        by_chap[u.chapter_id] += 1
    if len(by_chap) < 2:
        return None

    # Sort chapters deterministically by (count ascending, chapter_id) and pick minimal
    # held-out chapter subset meeting heldout_needed while leaving >= train_needed.
    chaps = sorted(by_chap.items(), key=lambda kv: (kv[1], kv[0]))
    total = sum(cnt for _, cnt in chaps)
    if total < train_needed + heldout_needed:
        return None

    # Try single-chapter heldout first, then greedy smallest chapters
    for cid, cnt in chaps:
        if cnt >= heldout_needed and (total - cnt) >= train_needed:
            train_c = sorted(c for c, _ in chaps if c != cid)
            return train_c, [cid]

    heldout_c: List[str] = []
    held_sum = 0
    for cid, cnt in chaps:
        heldout_c.append(cid)
        held_sum += cnt
        if held_sum >= heldout_needed:
            if (total - held_sum) >= train_needed:
                train_c = sorted(c for c, _ in chaps if c not in set(heldout_c))
                return train_c, sorted(heldout_c)
            break
    return None


def _normalize_rms(y: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    return y * (target_rms / rms)


def _apply_hard_clipping(mono: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = _normalize_rms(mono, target_rms=0.20)
    gain = float(rng.uniform(7.0, 11.0))
    return np.clip(y * gain, -1.0, 1.0)


def _apply_wide_stereo_bleed(mono: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = _normalize_rms(mono, target_rms=0.14)
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    delay = max(1, int(round(sr * float(rng.uniform(0.018, 0.035)))))
    delayed = np.zeros_like(y)
    delayed[delay:] = y[:-delay]
    f_pad = float(rng.uniform(280.0, 420.0))
    pad = (
        0.16 * np.sin(2.0 * math.pi * f_pad * t)
        + 0.11 * np.sin(2.0 * math.pi * (1.5 * f_pad) * t + 0.7)
        + 0.08 * np.sin(2.0 * math.pi * (2.0 * f_pad) * t + 1.4)
    )
    side_bleed = 0.85 * delayed + pad
    left = np.clip(0.85 * y + side_bleed, -0.95, 0.95)
    right = np.clip(0.85 * y - side_bleed, -0.95, 0.95)
    return np.stack([left, right], axis=1)


def _apply_low_mid_rumble(mono: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = _normalize_rms(mono, target_rms=0.10)
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    f1 = float(rng.uniform(145.0, 185.0))
    f2 = float(rng.uniform(195.0, 235.0))
    rumble = 0.24 * np.sin(2.0 * math.pi * f1 * t) + 0.20 * np.sin(2.0 * math.pi * f2 * t + 0.9)
    return np.clip(y + rumble, -0.95, 0.95)


def _apply_broadband_noise_breath(nframes: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=nframes)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(nframes, 1.0 / sr)
    mask = (freqs >= 350.0) & (freqs <= 5500.0)
    spec = spec * mask
    shaped = np.fft.irfft(spec, n=nframes)
    return np.clip(_normalize_rms(shaped, target_rms=0.12), -0.95, 0.95)


def _apply_dirty_edges(
    mono: np.ndarray, sr: int, rng: np.random.Generator
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Wrap a clean target utterance with 0.65-1.25s of quiet broadband breath/room hiss
    on head and tail. Records ONLY exact injected padding boundaries and original-clip
    sample coordinates (no heuristic speech-threshold fabrication).
    """
    head_sec = float(rng.uniform(0.65, 1.25))
    tail_sec = float(rng.uniform(0.65, 1.25))
    head_n = int(round(head_sec * sr))
    tail_n = int(round(tail_sec * sr))

    head_noise = rng.normal(0.0, 0.012, size=head_n)
    tail_noise = rng.normal(0.0, 0.012, size=tail_n)
    padded = np.concatenate([head_noise, mono, tail_noise])
    bounds = {
        "injected_head_samp": head_n,
        "injected_tail_samp": tail_n,
        "orig_clip_start_samp": head_n,
        "orig_clip_end_samp": head_n + len(mono),
        "total_samp": len(padded),
        "sample_rate": sr,
    }
    return np.clip(padded, -0.99, 0.99), bounds


def build_phase3_benchmark(
    corpus_root: str,
    output_dir: str,
    *,
    seed: int = 2026,
    target_speaker: Optional[str] = None,
    train_target_count: int = 36,
    eval_target_ref_count: int = 10,
    eval_source_count: int = 16,
    min_dur_sec: float = 2.5,
    max_dur_sec: float = 8.5,
    allow_same_chapter_split: bool = False,
) -> Dict[str, Any]:
    """
    Create a deterministic, chapter-disjoint, speaker-disjoint, equal-size Phase 3 benchmark.
    """
    rng = np.random.default_rng(seed)
    by_speaker = discover_libritts_r(corpus_root, min_dur_sec=min_dur_sec, max_dur_sec=max_dur_sec)
    if len(by_speaker) < 3:
        raise ValueError(
            f"Need at least 3 speakers (target, impostor, eval_source), found {len(by_speaker)} in {corpus_root}."
        )

    heldout_needed = eval_target_ref_count + 2  # +1 speaker_ref, +1 vc_prompt

    # Select target speaker: prefer one with a valid strict chapter-disjoint split!
    if target_speaker is not None:
        if target_speaker not in by_speaker:
            raise ValueError(f"Requested target speaker {target_speaker!r} not found in corpus.")
        tgt_spk = target_speaker
        chap_split = _find_chapter_disjoint_split(by_speaker[tgt_spk], train_target_count, heldout_needed)
    else:
        ranked = sorted(by_speaker.keys(), key=lambda s: (-len(by_speaker[s]), s))
        tgt_spk = ""
        chap_split = None
        for cand_spk in ranked:
            sp = _find_chapter_disjoint_split(by_speaker[cand_spk], train_target_count, heldout_needed)
            if sp is not None:
                tgt_spk = cand_spk
                chap_split = sp
                break
        if not tgt_spk:
            tgt_spk = ranked[0]

    tgt_utts = list(by_speaker[tgt_spk])
    if chap_split is not None:
        train_chaps, heldout_chaps = chap_split
        train_chap_set = set(train_chaps)
        heldout_chap_set = set(heldout_chaps)
        train_pool = [u for u in tgt_utts if u.chapter_id in train_chap_set]
        heldout_pool = [u for u in tgt_utts if u.chapter_id in heldout_chap_set]
        t_ord = rng.permutation(len(train_pool))
        h_ord = rng.permutation(len(heldout_pool))
        train_clean_utts = [train_pool[int(i)] for i in t_ord[:train_target_count]]
        heldout_ordered = [heldout_pool[int(i)] for i in h_ord[:heldout_needed]]
        chapter_disjoint = True
    else:
        if not allow_same_chapter_split:
            raise ValueError(
                f"No strict chapter-disjoint split possible for target speaker {tgt_spk!r} "
                f"(need train={train_target_count} + heldout={heldout_needed} across disjoint chapters). "
                "Adjust counts/target-speaker or pass --allow-same-chapter-split explicitly."
            )
        if len(tgt_utts) < train_target_count + heldout_needed:
            raise ValueError(
                f"Target speaker {tgt_spk!r} has only {len(tgt_utts)} eligible utterances "
                f"(need {train_target_count + heldout_needed})."
            )
        ord_all = rng.permutation(len(tgt_utts))
        train_clean_utts = [tgt_utts[int(i)] for i in ord_all[:train_target_count]]
        heldout_ordered = [tgt_utts[int(i)] for i in ord_all[train_target_count : train_target_count + heldout_needed]]
        train_chaps = sorted({u.chapter_id for u in train_clean_utts})
        heldout_chaps = sorted({u.chapter_id for u in heldout_ordered})
        chapter_disjoint = set(train_chaps).isdisjoint(set(heldout_chaps))

    speaker_ref_utt = heldout_ordered[0]
    vc_prompt_utt = heldout_ordered[1]
    eval_target_ref_utts = heldout_ordered[2 : 2 + eval_target_ref_count]

    # Disjoint impostor and eval_source speakers
    other_speakers = [s for s in sorted(by_speaker.keys()) if s != tgt_spk]
    half = max(1, len(other_speakers) // 2)
    impostor_speakers = other_speakers[:half]
    source_speakers = other_speakers[half:]

    impostor_candidates = [u for s in impostor_speakers for u in by_speaker[s]]
    source_candidates = [u for s in source_speakers for u in by_speaker[s]]

    # Equal-size pool math: total files in dirty_raw == train_target_count == len(oracle_full_clean)!
    # We REPLACE K slots of train_clean_utts (including n_impostor slots!) so both pools have
    # exact cardinality N (eliminating sample-count confounding at matched optimizer step budgets).
    n_clip = max(2, int(round(train_target_count * 0.08)))
    n_stereo = max(2, int(round(train_target_count * 0.08)))
    n_rumble = max(2, int(round(train_target_count * 0.08)))
    n_noise = max(2, int(round(train_target_count * 0.08)))
    n_impostor = max(3, int(round(train_target_count * 0.11)))

    n_total_bad = n_clip + n_stereo + n_rumble + n_noise + n_impostor
    n_clean_total = train_target_count - n_total_bad
    if n_clean_total < 6:
        raise ValueError(
            f"train_target_count={train_target_count} is too small for equal-size corruption pool "
            f"(corrupted={n_total_bad}, remaining clean={n_clean_total} < 6)."
        )
    if len(impostor_candidates) < n_impostor:
        raise ValueError(f"Not enough impostor utterances ({len(impostor_candidates)} < {n_impostor}).")
    if len(source_candidates) < eval_source_count:
        raise ValueError(f"Not enough eval source utterances ({len(source_candidates)} < {eval_source_count}).")

    imp_order = rng.permutation(len(impostor_candidates))[:n_impostor]
    selected_impostors = [impostor_candidates[int(i)] for i in imp_order]

    src_order = rng.permutation(len(source_candidates))[:eval_source_count]
    selected_sources = [source_candidates[int(i)] for i in src_order]

    out_root = os.path.abspath(output_dir)
    if os.path.exists(out_root):
        shutil.rmtree(out_root)
    dirs = {
        "oracle_full_clean": os.path.join(out_root, "oracle_full_clean"),
        "oracle_perfect_gate": os.path.join(out_root, "oracle_perfect_gate"),
        "dirty_raw": os.path.join(out_root, "dirty_raw"),
        "speaker_ref": os.path.join(out_root, "speaker_ref"),
        "vc_prompt": os.path.join(out_root, "vc_prompt"),
        "eval_target_refs": os.path.join(out_root, "eval_target_refs"),
        "eval_sources": os.path.join(out_root, "eval_sources"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # 1. Oracle Full Clean (all N clean target utterances, exact same total size N as dirty_raw)
    oracle_full_entries = []
    for idx, u in enumerate(train_clean_utts):
        dst = os.path.join(dirs["oracle_full_clean"], f"oracle_{idx:03d}_{u.utt_id}.wav")
        shutil.copy2(u.wav_path, dst)
        oracle_full_entries.append(
            {
                "filename": os.path.basename(dst),
                "path": dst,
                "utt_id": u.utt_id,
                "speaker_id": u.speaker_id,
                "chapter_id": u.chapter_id,
                "transcript": u.transcript,
                "duration_sec": u.duration_sec,
                "sha256": _sha256(dst),
            }
        )

    # 2. Oracle Perfect Gate (exact uncorrupted clean subset of dirty_raw, size N - K)
    surviving_clean_utts = train_clean_utts[:n_clean_total]
    oracle_perfect_entries = []
    for idx, u in enumerate(surviving_clean_utts):
        dst = os.path.join(dirs["oracle_perfect_gate"], f"perfect_{idx:03d}_{u.utt_id}.wav")
        shutil.copy2(u.wav_path, dst)
        oracle_perfect_entries.append(
            {
                "filename": os.path.basename(dst),
                "path": dst,
                "utt_id": u.utt_id,
                "speaker_id": u.speaker_id,
                "chapter_id": u.chapter_id,
                "transcript": u.transcript,
                "duration_sec": u.duration_sec,
                "sha256": _sha256(dst),
            }
        )

    # 3. Export disjoint held-out reference, prompt, and eval sets
    spk_ref_dst = os.path.join(dirs["speaker_ref"], f"ref_{speaker_ref_utt.utt_id}.wav")
    shutil.copy2(speaker_ref_utt.wav_path, spk_ref_dst)

    vc_prompt_dst = os.path.join(dirs["vc_prompt"], f"prompt_{vc_prompt_utt.utt_id}.wav")
    shutil.copy2(vc_prompt_utt.wav_path, vc_prompt_dst)

    eval_target_entries = []
    for idx, u in enumerate(eval_target_ref_utts):
        dst = os.path.join(dirs["eval_target_refs"], f"tgt_ref_{idx:03d}_{u.utt_id}.wav")
        shutil.copy2(u.wav_path, dst)
        eval_target_entries.append(
            {
                "filename": os.path.basename(dst),
                "path": dst,
                "utt_id": u.utt_id,
                "speaker_id": u.speaker_id,
                "chapter_id": u.chapter_id,
                "transcript": u.transcript,
                "duration_sec": u.duration_sec,
                "sha256": _sha256(dst),
            }
        )

    eval_source_entries = []
    for idx, u in enumerate(selected_sources):
        dst = os.path.join(dirs["eval_sources"], f"src_{idx:03d}_{u.utt_id}.wav")
        shutil.copy2(u.wav_path, dst)
        eval_source_entries.append(
            {
                "filename": os.path.basename(dst),
                "path": dst,
                "utt_id": u.utt_id,
                "speaker_id": u.speaker_id,
                "chapter_id": u.chapter_id,
                "transcript": u.transcript,
                "duration_sec": u.duration_sec,
                "sha256": _sha256(dst),
            }
        )

    # 4. Build equal-size Dirty Raw pool (exact size N == train_target_count!)
    n_clean_dirty_edges = n_clean_total // 2
    n_clean_pure = n_clean_total - n_clean_dirty_edges

    role_assignments: List[Tuple[str, UtteranceInfo]] = []
    cursor = 0
    for role, cnt in (
        ("clean", n_clean_pure),
        ("clean_dirty_edges", n_clean_dirty_edges),
        ("hard_clipping", n_clip),
        ("wide_stereo_bleed", n_stereo),
        ("low_mid_rumble", n_rumble),
        ("broadband_noise_breath", n_noise),
    ):
        for u in train_clean_utts[cursor : cursor + cnt]:
            role_assignments.append((role, u))
        cursor += cnt
    # Replace the remaining n_impostor slots with real off-speaker impostors
    for u in selected_impostors:
        role_assignments.append(("off_speaker_impostor", u))

    assert len(role_assignments) == train_target_count, "Equal-size pool invariant violated!"

    shuf = rng.permutation(len(role_assignments))
    dirty_entries: List[Dict[str, Any]] = []
    transcript_by_stem: Dict[str, str] = {}

    for out_idx, r_idx in enumerate(shuf):
        role, u = role_assignments[int(r_idx)]
        fname = f"clip_{out_idx:03d}.wav"
        dst = os.path.join(dirs["dirty_raw"], fname)
        mono, sr = _read_wav_mono_float(u.wav_path)
        edge_bounds: Optional[Dict[str, int]] = None

        if role == "clean":
            _write_wav_pcm16(dst, mono, sr)
            is_corrupted = False
            expected_keep = True
        elif role == "clean_dirty_edges":
            padded, edge_bounds = _apply_dirty_edges(mono, sr, rng)
            _write_wav_pcm16(dst, padded, sr)
            is_corrupted = False
            expected_keep = True
        elif role == "hard_clipping":
            _write_wav_pcm16(dst, _apply_hard_clipping(mono, rng), sr)
            is_corrupted = True
            expected_keep = False
        elif role == "wide_stereo_bleed":
            _write_wav_pcm16(dst, _apply_wide_stereo_bleed(mono, sr, rng), sr)
            is_corrupted = True
            expected_keep = False
        elif role == "low_mid_rumble":
            _write_wav_pcm16(dst, _apply_low_mid_rumble(mono, sr, rng), sr)
            is_corrupted = True
            expected_keep = False
        elif role == "broadband_noise_breath":
            _write_wav_pcm16(dst, _apply_broadband_noise_breath(len(mono), sr, rng), sr)
            is_corrupted = True
            expected_keep = False
        elif role == "off_speaker_impostor":
            _write_wav_pcm16(dst, mono, sr)
            is_corrupted = True
            expected_keep = False
        else:  # pragma: no cover
            raise RuntimeError(f"Unexpected role: {role}")

        stem = os.path.splitext(fname)[0]
        if role in ("clean", "clean_dirty_edges"):
            transcript_by_stem[stem] = u.transcript

        dirty_entries.append(
            {
                "filename": fname,
                "stem": stem,
                "path": dst,
                "utt_id": u.utt_id,
                "speaker_id": u.speaker_id,
                "chapter_id": u.chapter_id,
                "transcript": u.transcript,
                "category": role,
                "is_corrupted": is_corrupted,
                "expected_keep": expected_keep,
                "edge_bounds": edge_bounds,
                "sample_rate": sr,
                "sha256": _sha256(dst),
            }
        )

    # Strict disjointness assertions (utterance, speaker, and chapter when required)
    train_utt_ids = {u.utt_id for u in train_clean_utts}
    eval_utt_ids = {speaker_ref_utt.utt_id, vc_prompt_utt.utt_id} | {u.utt_id for u in eval_target_ref_utts}
    assert train_utt_ids.isdisjoint(eval_utt_ids), "Target train/eval utterance overlap detected!"
    assert tgt_spk not in set(impostor_speakers), "Target speaker leaked into impostor pool!"
    assert tgt_spk not in set(source_speakers), "Target speaker leaked into source pool!"
    assert set(impostor_speakers).isdisjoint(set(source_speakers)), "Impostor/source speaker overlap!"
    if not allow_same_chapter_split:
        assert set(train_chaps).isdisjoint(set(heldout_chaps)), "Chapter leakage detected between train and heldout!"

    category_counts: Dict[str, int] = defaultdict(int)
    for item in dirty_entries:
        category_counts[item["category"]] += 1

    manifest: Dict[str, Any] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "corpus": {
            "name": "LibriTTS-R (dev-clean)",
            "url": LIBRITTS_R_DEV_CLEAN_URL,
            "license": LIBRITTS_R_LICENSE,
            "citation": LIBRITTS_R_CITATION,
            "root": os.path.abspath(corpus_root),
        },
        "splits": {
            "target_speaker_id": tgt_spk,
            "target_train_chapters": train_chaps,
            "target_heldout_chapters": heldout_chaps,
            "chapter_disjoint": chapter_disjoint,
            "impostor_speaker_ids": sorted({u.speaker_id for u in selected_impostors}),
            "source_speaker_ids": sorted({u.speaker_id for u in selected_sources}),
            "disjoint_verified": True,
        },
        "counts": {
            "oracle_full_clean": len(oracle_full_entries),
            "oracle_perfect_gate": len(oracle_perfect_entries),
            "dirty_raw_total": len(dirty_entries),
            "equal_pool_size_verified": (len(oracle_full_entries) == len(dirty_entries)),
            "dirty_raw_by_category": dict(sorted(category_counts.items())),
            "eval_target_refs": len(eval_target_entries),
            "eval_sources": len(eval_source_entries),
        },
        "directories": dirs,
        "speaker_ref": {
            "path": spk_ref_dst,
            "utt_id": speaker_ref_utt.utt_id,
            "speaker_id": speaker_ref_utt.speaker_id,
            "chapter_id": speaker_ref_utt.chapter_id,
            "transcript": speaker_ref_utt.transcript,
            "sha256": _sha256(spk_ref_dst),
        },
        "vc_prompt": {
            "path": vc_prompt_dst,
            "utt_id": vc_prompt_utt.utt_id,
            "speaker_id": vc_prompt_utt.speaker_id,
            "chapter_id": vc_prompt_utt.chapter_id,
            "transcript": vc_prompt_utt.transcript,
            "sha256": _sha256(vc_prompt_dst),
        },
        "oracle_full_clean": oracle_full_entries,
        "oracle_perfect_gate": oracle_perfect_entries,
        "dirty_raw": dirty_entries,
        "eval_target_refs": eval_target_entries,
        "eval_sources": eval_source_entries,
        "clean_transcripts_by_stem": transcript_by_stem,
    }

    manifest_path = os.path.join(out_root, "benchmark_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3 open-licensed LibriTTS-R ablation benchmark.")
    parser.add_argument("--corpus", required=True, help="Path to extracted LibriTTS-R dev-clean directory")
    parser.add_argument("--out", "-o", required=True, help="Output benchmark directory")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-speaker", default=None)
    parser.add_argument("--train-count", type=int, default=36)
    parser.add_argument("--eval-ref-count", type=int, default=10)
    parser.add_argument("--eval-source-count", type=int, default=16)
    parser.add_argument("--allow-same-chapter-split", action="store_true")
    args = parser.parse_args(argv)

    manifest = build_phase3_benchmark(
        args.corpus,
        args.out,
        seed=args.seed,
        target_speaker=args.target_speaker,
        train_target_count=args.train_count,
        eval_target_ref_count=args.eval_ref_count,
        eval_source_count=args.eval_source_count,
        allow_same_chapter_split=args.allow_same_chapter_split,
    )
    print("=== Phase 3 Benchmark Prepared ===")
    print(
        f"Target speaker : {manifest['splits']['target_speaker_id']} "
        f"(chapter_disjoint={manifest['splits']['chapter_disjoint']})"
    )
    print(
        f"Equal pools    : oracle_full_clean={manifest['counts']['oracle_full_clean']} | "
        f"dirty_raw={manifest['counts']['dirty_raw_total']} | "
        f"oracle_perfect_gate={manifest['counts']['oracle_perfect_gate']}"
    )
    print(f"Categories     : {manifest['counts']['dirty_raw_by_category']}")
    print(f"Manifest       : {os.path.join(os.path.abspath(args.out), 'benchmark_manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
