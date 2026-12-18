"""
Shared exporter contract, transactional staging, non-destructive safety guards,
explicit stereo-promotion conversion, and post-conversion WAV validation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import uuid
import wave
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from prismclean.core.review import (
    EffectiveRecordDecision,
    ValidatedManifest,
    compute_file_sha256,
    is_path_within,
    load_and_validate_manifest,
    resolve_effective_decisions,
)


VALID_PROMOTED_STEREO_POLICIES = ("refuse_unsafe", "left", "right", "mid")
EXPORT_RECEIPT_SCHEMA_VERSION = 1


class ExportError(ValueError):
    """Base error for dataset export validation or safety failures."""


class ExportEmptyError(ExportError):
    """Raised when zero slices survive eligibility and framework bounds."""


class AudioConversionError(RuntimeError):
    """Raised when resampling/conversion fails or produces invalid/truncated WAV."""


class AudioValidationError(ExportError):
    """Raised when an audio slice fails post-conversion or stereo-safety checks."""


@dataclass
class ValidatedWavMetrics:
    nframes: int
    sample_rate: int
    channels: int
    sample_width: int
    duration_sec: float
    rms_db: float
    peak_db: float
    sha256: str
    conversion_note: str


class DatasetExporter(ABC):
    """Base contract for verified downstream training-framework exporters."""

    framework_name: str = ""

    @abstractmethod
    def export(self, manifest_path: str, output_dir: str) -> Dict[str, Any]:
        """Convert a PrismClean run manifest into a verified target framework dataset."""


def _fs_key(text: str) -> str:
    return unicodedata.normalize("NFD", text.casefold())


def _write_mono_pcm16_wav_atomic(path: str, mono: np.ndarray, sr: int) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    clipped = np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)
    pcm = (clipped * 32767.0).astype(np.int16)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_exp_", suffix=".wav")
    os.close(fd)
    try:
        with wave.open(tmp_path, "wb") as w:
            w.setnchannels(1)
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


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_rcpt_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _read_wav_pcm_channels(filepath: str) -> Tuple[np.ndarray, int, int, int]:
    """Read PCM WAV directly via stdlib wave, returning (float64 [N, ch], sr, nch, sw)."""
    try:
        with wave.open(filepath, "rb") as w:
            nch = w.getnchannels()
            sr = w.getframerate()
            sw = w.getsampwidth()
            nframes = w.getnframes()
            raw = w.readframes(nframes)
    except Exception as exc:
        raise AudioValidationError(f"Failed to read WAV file {filepath}: {exc}") from exc

    expected_bytes = nframes * nch * sw
    if len(raw) != expected_bytes:
        raise AudioValidationError(
            f"Truncated WAV payload in {filepath}: expected {expected_bytes} bytes, got {len(raw)}."
        )
    if nframes == 0:
        raise AudioValidationError(f"WAV file has zero frames: {filepath}")

    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise AudioValidationError(f"Unsupported WAV sample width {sw} in {filepath}")

    data = pcm.reshape(nframes, nch)
    if not np.all(np.isfinite(data)):
        raise AudioValidationError(f"Non-finite audio samples in {filepath}")
    return data, sr, nch, sw


def validate_exported_mono_wav(
    filepath: str,
    expected_sr: int,
    *,
    min_rms_db: float = -55.0,
    conversion_note: str = "",
) -> ValidatedWavMetrics:
    """Independently re-read and validate an exported mono PCM16 WAV on disk."""
    if not os.path.isfile(filepath):
        raise AudioConversionError(f"Expected exported WAV does not exist: {filepath}")
    data, sr, nch, sw = _read_wav_pcm_channels(filepath)
    if nch != 1:
        raise AudioConversionError(f"Exported WAV {filepath} has {nch} channels; expected mono (1).")
    if sw != 2:
        raise AudioConversionError(f"Exported WAV {filepath} has sample width {sw}; expected PCM16 (2).")
    if sr != expected_sr:
        raise AudioConversionError(f"Exported WAV {filepath} has SR {sr}; expected {expected_sr}.")

    mono = data[:, 0]
    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    rms_db = 20.0 * math.log10(rms + 1e-12)
    peak_db = 20.0 * math.log10(peak + 1e-12)
    if not math.isfinite(rms_db) or rms_db < min_rms_db:
        raise AudioValidationError(
            f"Exported WAV {os.path.basename(filepath)} is silent/near-silent "
            f"(RMS={rms_db:.1f} dBFS < {min_rms_db:.1f} dBFS); refusing to publish silent training data."
        )

    return ValidatedWavMetrics(
        nframes=len(mono),
        sample_rate=sr,
        channels=nch,
        sample_width=sw,
        duration_sec=len(mono) / float(sr),
        rms_db=round(rms_db, 2),
        peak_db=round(peak_db, 2),
        sha256=compute_file_sha256(filepath),
        conversion_note=conversion_note,
    )


def _resample_mono_wav_subprocess(in_wav: str, out_wav: str, target_sr: int) -> str:
    """
    Resample a mono WAV to target_sr PCM16 mono using macOS afconvert or ffmpeg.
    Tries afconvert first when present (matching AudioVocalAdapter), falling back to
    ffmpeg if afconvert is unavailable or fails. Fails fast if all available tools fail
    or neither tool exists in PATH.
    """
    errors: List[str] = []

    afconvert_bin = shutil.which("afconvert")
    if afconvert_bin:
        res = subprocess.run(
            [
                afconvert_bin,
                "-f",
                "WAVE",
                "-d",
                f"LEI16@{target_sr}",
                "-c",
                "1",
                in_wav,
                out_wav,
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and os.path.isfile(out_wav):
            return "afconvert"
        errors.append(f"afconvert(rc={res.returncode}): {res.stderr.strip()}")
        if os.path.exists(out_wav):
            try:
                os.unlink(out_wav)
            except OSError:
                pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                in_wav,
                "-vn",
                "-ar",
                str(target_sr),
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                out_wav,
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and os.path.isfile(out_wav):
            return "ffmpeg"
        errors.append(f"ffmpeg(rc={res.returncode}): {res.stderr.strip()}")
        if os.path.exists(out_wav):
            try:
                os.unlink(out_wav)
            except OSError:
                pass

    if not afconvert_bin and not ffmpeg_bin:
        raise AudioConversionError(
            f"Cannot resample {in_wav} to {target_sr} Hz: neither afconvert nor ffmpeg found in PATH."
        )
    raise AudioConversionError(
        f"Resampling to {target_sr} Hz failed for {in_wav}: {'; '.join(errors)}"
    )


def convert_record_to_mono_wav(
    eff: EffectiveRecordDecision,
    dest_wav: str,
    target_sr: int,
    *,
    promoted_stereo_policy: str = "refuse_unsafe",
    min_rms_db: float = -55.0,
) -> ValidatedWavMetrics:
    """
    Convert a kept slice (cleaned mono OR promoted-from-quarantine stereo) into a
    validated target_sr PCM16 mono WAV at dest_wav.

    Enforces explicit stereo safety for promoted quarantine clips so phase-inverted
    audio (L == -R) can never silently collapse into a zero-energy WAV.
    """
    if promoted_stereo_policy not in VALID_PROMOTED_STEREO_POLICIES:
        raise ValueError(
            f"Invalid promoted_stereo_policy {promoted_stereo_policy!r}; "
            f"expected one of {VALID_PROMOTED_STEREO_POLICIES}."
        )
    if eff.artifact_status == "disallowed":
        raise AudioValidationError(
            f"Disallowed audio artifact path (symlink escape or outside run cleaned/quarantine) "
            f"for slice {eff.record_id!r}"
        )
    src_path = eff.artifact_path
    if eff.artifact_status != "ok" or not src_path or not os.path.isfile(src_path):
        raise AudioValidationError(
            f"Missing audio artifact for slice {eff.record_id!r}: {src_path!r}"
        )

    data, in_sr, nch, _ = _read_wav_pcm_channels(src_path)
    notes: List[str] = []

    if nch == 1:
        mono = data[:, 0]
        notes.append("source_mono")
    else:
        L = data[:, 0]
        R = data[:, 1]
        l_rms = float(np.sqrt(np.mean(L ** 2)))
        r_rms = float(np.sqrt(np.mean(R ** 2)))
        mid = 0.5 * (L + R)
        mid_rms = float(np.sqrt(np.mean(mid ** 2)))
        if float(np.std(L)) > 1e-7 and float(np.std(R)) > 1e-7:
            lr_corr = float(np.clip(np.corrcoef(L, R)[0, 1], -1.0, 1.0))
        else:
            lr_corr = 1.0
        max_ch_rms = max(l_rms, r_rms)

        if promoted_stereo_policy == "left":
            mono = L
            notes.append(f"stereo_to_mono=left (lr_corr={lr_corr:.2f})")
        elif promoted_stereo_policy == "right":
            mono = R
            notes.append(f"stereo_to_mono=right (lr_corr={lr_corr:.2f})")
        elif promoted_stereo_policy == "mid":
            mono = mid
            notes.append(f"stereo_to_mono=mid (lr_corr={lr_corr:.2f})")
        else:  # refuse_unsafe
            if max_ch_rms > 1e-5 and (mid_rms < 0.5 * max_ch_rms or lr_corr < 0.2):
                raise AudioValidationError(
                    f"Refusing unsafe stereo-to-mono downmix for slice {eff.record_id!r} "
                    f"(promoted_from_quarantine={eff.promoted_from_quarantine}, "
                    f"L/R corr={lr_corr:.2f}, Mid/MaxCh={mid_rms / max_ch_rms:.2f}). "
                    "Use --promoted-stereo left or --promoted-stereo right, or keep this slice quarantined."
                )
            mono = mid
            notes.append(f"stereo_to_mono=safe_mid (lr_corr={lr_corr:.2f})")

    if in_sr == target_sr:
        _write_mono_pcm16_wav_atomic(dest_wav, mono, target_sr)
        notes.append(f"sr_exact={target_sr}")
    else:
        with tempfile.TemporaryDirectory(prefix=".prismclean_resamp_") as td:
            mono_in = os.path.join(td, "mono_in.wav")
            _write_mono_pcm16_wav_atomic(mono_in, mono, in_sr)
            tool = _resample_mono_wav_subprocess(mono_in, dest_wav, target_sr)
            notes.append(f"resampled={in_sr}->{target_sr} via {tool}")

    return validate_exported_mono_wav(
        dest_wav,
        expected_sr=target_sr,
        min_rms_db=min_rms_db,
        conversion_note="; ".join(notes),
    )


def sanitize_ascii_filename_stem(raw_id: str) -> str:
    """Convert an arbitrary record_id into a deterministic ASCII-safe stem for RVC."""
    norm = unicodedata.normalize("NFKD", raw_id)
    ascii_only = norm.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_only).strip("_")
    return cleaned or "slice"


def build_unique_export_filenames(
    record_ids: Sequence[str],
    *,
    ascii_only: bool = False,
) -> Dict[str, str]:
    """
    Build deterministic, NFD + case-insensitively unique `.wav` filenames for record_ids.
    """
    assigned_keys: Set[str] = set()
    mapping: Dict[str, str] = {}
    for rec_id in record_ids:
        stem = sanitize_ascii_filename_stem(rec_id) if ascii_only else rec_id
        candidate = f"{stem}.wav"
        suffix = 2
        while _fs_key(candidate) in assigned_keys:
            candidate = f"{stem}__{suffix}.wav"
            suffix += 1
        assigned_keys.add(_fs_key(candidate))
        mapping[rec_id] = candidate
    return mapping


def collect_protected_paths_and_inodes(
    manifest: ValidatedManifest,
) -> Tuple[Set[str], Set[Tuple[int, int]], Set[str]]:
    """Collect protected file keys, (st_dev, st_ino) pairs, and protected directories."""
    protected_file_keys: Set[str] = set()
    protected_inodes: Set[Tuple[int, int]] = set()
    protected_dirs: Set[str] = set()

    def _add_file(p: Optional[str]) -> None:
        if not p:
            return
        real = os.path.realpath(p)
        protected_file_keys.add(_fs_key(real))
        if os.path.exists(real):
            try:
                st = os.stat(real)
                protected_inodes.add((st.st_dev, st.st_ino))
            except OSError:
                pass
        protected_dirs.add(_fs_key(os.path.realpath(os.path.dirname(real))))

    _add_file(manifest.manifest_path)
    cleaned_dir = os.path.join(manifest.run_dir, "cleaned")
    quar_dir = os.path.join(manifest.run_dir, "quarantine")
    protected_dirs.add(_fs_key(os.path.realpath(cleaned_dir)))
    protected_dirs.add(_fs_key(os.path.realpath(quar_dir)))
    protected_dirs.add(_fs_key(os.path.realpath(manifest.run_dir)))

    for rec in manifest.records:
        _add_file(rec.get("output_path"))
        meta = rec.get("metadata") or {}
        src = meta.get("source_path")
        if isinstance(src, str) and src:
            _add_file(src)

    return protected_file_keys, protected_inodes, protected_dirs


def preflight_export_target(
    manifest: ValidatedManifest,
    output_dir: str,
    audio_subdir_name: str,
    planned_filenames: Sequence[str],
    *,
    clean_target: bool = False,
    strict_flat_audio_dir: bool = False,
) -> Tuple[str, str]:
    """
    Non-destructive pre-flight guard for exporters BEFORE writing any file:
    - Refuses output_dir or audio_subdir colliding with source/run/cleaned/quarantine dirs,
      symlink targets pointing to protected locations, or hardlinks sharing protected inodes.
    - Refuses non-empty existing target audio_subdir unless clean_target=True.
    - Verifies zero NFD+casefold filename collisions.
    """
    out_abs = os.path.abspath(output_dir)
    if os.path.islink(out_abs):
        raise ExportError(f"Refusing to export through symlinked output_dir: {out_abs}")
    audio_dir = os.path.join(out_abs, audio_subdir_name)
    if os.path.islink(audio_dir):
        raise ExportError(f"Refusing to export through symlinked audio directory: {audio_dir}")

    protected_files, protected_inodes, protected_dirs = collect_protected_paths_and_inodes(manifest)

    out_real_key = _fs_key(os.path.realpath(out_abs))
    audio_real_key = _fs_key(os.path.realpath(audio_dir))

    if out_real_key in protected_dirs or audio_real_key in protected_dirs:
        raise ExportError(
            f"Refusing to export into a protected source or PrismClean run directory: {out_abs}"
        )

    # Refuse if output_dir would overwrite/delete manifest run_dir or any source file inside it
    for rec in manifest.records:
        meta = rec.get("metadata") or {}
        src = meta.get("source_path")
        if isinstance(src, str) and src and is_path_within(src, out_abs):
            raise ExportError(
                f"Refusing to export into ancestor directory of source audio ({src}): {out_abs}"
            )
    if is_path_within(manifest.manifest_path, out_abs):
        raise ExportError(
            f"Refusing to export into ancestor directory of manifest.json: {out_abs}"
        )

    if os.path.exists(audio_dir):
        if not os.path.isdir(audio_dir):
            raise ExportError(f"Target audio path exists and is not a directory: {audio_dir}")
        existing_entries = os.listdir(audio_dir)
        if existing_entries and not clean_target:
            raise ExportError(
                f"Target audio directory already exists and is non-empty ({len(existing_entries)} items): "
                f"{audio_dir}. Choose a fresh output directory or pass --clean-target."
            )
        if existing_entries and clean_target:
            # Verify nothing inside existing audio_dir is a protected file/hardlink before replacing
            for root, dirs, files in os.walk(audio_dir):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    if not os.path.islink(fpath):
                        st = os.stat(fpath)
                        if (st.st_dev, st.st_ino) in protected_inodes:
                            raise ExportError(
                                f"Refusing to clean target containing hardlink to protected audio: {fpath}"
                            )
                    if _fs_key(os.path.realpath(fpath)) in protected_files:
                        raise ExportError(
                            f"Refusing to clean target referencing protected file: {fpath}"
                        )

    seen_keys: Set[str] = set()
    for fname in planned_filenames:
        if "/" in fname or "\\" in fname or fname in (".", "..") or fname.startswith("."):
            raise ExportError(f"Unsafe planned export filename: {fname!r}")
        planned = os.path.join(audio_dir, fname)
        if os.path.islink(planned):
            raise ExportError(f"Refusing to overwrite symlinked target file: {planned}")
        planned_real = os.path.realpath(planned)
        pk = _fs_key(planned_real)
        if pk in protected_files:
            raise ExportError(f"Refusing to overwrite protected file: {planned_real}")
        if os.path.exists(planned_real):
            st_out = os.stat(planned_real)
            if (st_out.st_dev, st_out.st_ino) in protected_inodes:
                raise ExportError(
                    f"Refusing to overwrite hardlink/same-inode target of protected file: {planned_real}"
                )
        if pk in seen_keys:
            raise ExportError(f"Duplicate NFD+casefold planned export path: {planned_real}")
        seen_keys.add(pk)

    return out_abs, audio_dir


def check_target_file_not_protected(
    manifest: ValidatedManifest,
    target_path: str,
) -> None:
    """Refuse if target_path is a directory, symlink, or collides (path/inode) with protected files."""
    if os.path.islink(target_path):
        raise ExportError(f"Refusing to overwrite symlinked target file: {target_path}")
    if os.path.isdir(target_path):
        raise ExportError(f"Target output file path is an existing directory: {target_path}")
    protected_files, protected_inodes, _ = collect_protected_paths_and_inodes(manifest)
    real = os.path.realpath(target_path)
    if _fs_key(real) in protected_files:
        raise ExportError(f"Refusing to overwrite protected file: {real}")
    if os.path.exists(real):
        st = os.stat(real)
        if (st.st_dev, st.st_ino) in protected_inodes:
            raise ExportError(
                f"Refusing to overwrite hardlink/same-inode target of protected file: {real}"
            )


def publish_staged_transaction(
    staged_audio_dir: str,
    final_audio_dir: str,
    staged_files: Sequence[Tuple[str, str]],
    *,
    clean_target: bool = False,
    post_commit_check: Optional[Callable[[], None]] = None,
) -> None:
    """
    Transactionally publish staged_audio_dir AND every (staged_file, final_file) pair.
    Keeps backups of ALL replaced destinations until EVERY target is committed and
    post_commit_check() passes. On any failure at any step, rolls back all newly
    published targets and restores all prior backups intact.
    """
    for _, final_file in staged_files:
        if os.path.islink(final_file):
            raise ExportError(f"Refusing to overwrite symlinked target file: {final_file}")
        if os.path.isdir(final_file):
            raise ExportError(f"Target output file path is an existing directory: {final_file}")

    parent = os.path.dirname(os.path.abspath(final_audio_dir))
    os.makedirs(parent, exist_ok=True)
    tx_tag = uuid.uuid4().hex[:10]

    # Each entry: (final_path, backup_path_or_None, is_dir)
    committed: List[Tuple[str, Optional[str], bool]] = []
    backups_to_delete: List[Tuple[str, bool]] = []

    try:
        # 1. Commit audio directory (register rollback entry IMMEDIATELY after backup move)
        audio_bak: Optional[str] = None
        if os.path.exists(final_audio_dir):
            audio_bak = os.path.join(parent, f".prismclean_bak_dir_{tx_tag}")
            os.replace(final_audio_dir, audio_bak)
            committed.append((final_audio_dir, audio_bak, True))
            backups_to_delete.append((audio_bak, True))
        os.replace(staged_audio_dir, final_audio_dir)
        if audio_bak is None:
            committed.append((final_audio_dir, None, True))

        # 2. Commit each staged file (register rollback entry IMMEDIATELY after backup move)
        for idx, (staged_file, final_file) in enumerate(staged_files):
            f_parent = os.path.dirname(os.path.abspath(final_file))
            os.makedirs(f_parent, exist_ok=True)
            file_bak: Optional[str] = None
            if os.path.exists(final_file):
                file_bak = os.path.join(f_parent, f".prismclean_bak_file_{idx}_{tx_tag}")
                os.replace(final_file, file_bak)
                committed.append((final_file, file_bak, False))
                backups_to_delete.append((file_bak, False))
            os.replace(staged_file, final_file)
            if file_bak is None:
                committed.append((final_file, None, False))

        # 3. Optional post-commit verification while backups are still intact
        if post_commit_check is not None:
            post_commit_check()
    except Exception:
        # Roll back all committed targets in reverse order & restore all backups
        for final_path, backup_path, is_dir in reversed(committed):
            try:
                if os.path.exists(final_path):
                    if is_dir:
                        shutil.rmtree(final_path, ignore_errors=True)
                    else:
                        os.unlink(final_path)
                if backup_path and os.path.exists(backup_path):
                    os.replace(backup_path, final_path)
            except OSError:
                pass
        raise
    else:
        for bak_path, is_dir in backups_to_delete:
            if os.path.exists(bak_path):
                if is_dir:
                    shutil.rmtree(bak_path, ignore_errors=True)
                else:
                    try:
                        os.unlink(bak_path)
                    except OSError:
                        pass


def publish_staged_audio_dir(
    staged_audio_dir: str,
    final_audio_dir: str,
    *,
    clean_target: bool = False,
) -> None:
    """Backward-compatible wrapper around publish_staged_transaction for directory-only swap."""
    publish_staged_transaction(staged_audio_dir, final_audio_dir, [], clean_target=clean_target)


def load_manifest_and_decisions(
    manifest_path: str,
    *,
    use_overrides: bool = True,
    overrides_path: Optional[str] = None,
) -> Tuple[ValidatedManifest, List[EffectiveRecordDecision], Dict[str, Any]]:
    manifest = load_and_validate_manifest(manifest_path)
    decisions, ov_state = resolve_effective_decisions(
        manifest, use_overrides=use_overrides, overrides_path=overrides_path
    )
    return manifest, decisions, ov_state
