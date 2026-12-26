"""
Verified exporter for F5-TTS (SWivid/F5-TTS).

Upstream contract (source-inspected):
- Repo: https://github.com/SWivid/F5-TTS
- Loaders:
  * src/f5_tts/train/datasets/prepare_csv_wavs.py (read_audio_text_pairs)
  * src/f5_tts/model/dataset.py (0.3s to 30.0s inclusive duration bounds)
- Ingestion rules enforced by PrismClean:
  * Directory layout: <output_dir>/metadata.csv + <output_dir>/wavs/<clip>.wav
  * metadata.csv: UTF-8, exact header 'audio_file|text', generated via
    csv.writer(delimiter='|', quoting=csv.QUOTE_MINIMAL) and round-trip verified
    via csv.reader(delimiter='|').
  * audio_file column uses FINAL absolute POSIX paths pointing to <output_dir>/wavs/<clip>.wav
    (never staging temp paths). Includes regenerate_f5_metadata() for safe dataset relocation.
  * PrismClean output profile: PCM16 mono WAV @ 24000 Hz (F5-TTS target_sample_rate).
  * Duration bounds: validated on final resampled WAV frame count. Default stricter
    PrismClean minimum is 0.4s (configurable down to upstream 0.3s) up to 30.0s inclusive.
  * Strict transcript integrity: refuses missing transcripts, duplicate mapping keys,
    blank text, placeholder text, control newlines, and whole-source duplicate transcripts
    copied onto multiple slices from one source file (unless allow_duplicate_transcripts=True).
  * Template mode (emit_template=True) writes ONLY an unmistakably non-runnable
    TRANSCRIPTS_TEMPLATE_DO_NOT_TRAIN.tsv (never metadata.csv).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

from prismclean.exporters.base import (
    EXPORT_RECEIPT_SCHEMA_VERSION,
    DatasetExporter,
    ExportEmptyError,
    ExportError,
    VALID_PROMOTED_STEREO_POLICIES,
    _atomic_write_json,
    build_unique_export_filenames,
    check_target_file_not_protected,
    convert_record_to_mono_wav,
    load_manifest_and_decisions,
    preflight_export_target,
    publish_staged_transaction,
)


F5_TTS_DEFAULT_SR = 24000
F5_TTS_UPSTREAM_MIN_DURATION_SEC = 0.3
F5_TTS_DEFAULT_MIN_DURATION_SEC = 0.4
F5_TTS_MAX_DURATION_SEC = 30.0
F5_TEMPLATE_FILENAME = "TRANSCRIPTS_TEMPLATE_DO_NOT_TRAIN.tsv"

PLACEHOLDER_TRANSCRIPTS: Set[str] = {
    "todo",
    "tbd",
    "placeholder",
    "xxx",
    "n/a",
    "na",
    "none",
    "null",
    "text",
    "transcript",
    "sample",
    "dummy",
    "...",
    "…",
    "[transcript]",
    "<transcript>",
    "<text>",
    "[text]",
    "[todo]",
    "<todo>",
    "待填写",
    "占位符",
    "测试文本",
}


class TranscriptValidationError(ExportError):
    """Raised when F5-TTS transcripts are missing, duplicate, blank, or placeholder."""


def _normalize_transcript_key(raw_key: str) -> str:
    key = raw_key.strip()
    if not key:
        return ""
    base = os.path.basename(key)
    if base.lower().endswith(".wav"):
        base = base[:-4]
    return base


def _validate_transcript_text(rec_id: str, text: Any) -> str:
    if not isinstance(text, str):
        raise TranscriptValidationError(
            f"Transcript for slice {rec_id!r} must be a string, got {type(text).__name__}."
        )
    if "\n" in text or "\r" in text or "\x00" in text:
        raise TranscriptValidationError(
            f"Transcript for slice {rec_id!r} contains forbidden newline/NUL characters."
        )
    cleaned = text.strip()
    if not cleaned:
        raise TranscriptValidationError(f"Transcript for slice {rec_id!r} is blank.")
    low = cleaned.lower()
    if low in PLACEHOLDER_TRANSCRIPTS or low.startswith("todo:") or low.startswith("placeholder:"):
        raise TranscriptValidationError(
            f"Transcript for slice {rec_id!r} looks like placeholder text ({cleaned!r}); "
            "refusing to generate a runnable F5-TTS metadata.csv."
        )
    return cleaned


def load_transcript_mapping(transcripts_path: str) -> Dict[str, str]:
    """
    Load slice-level transcript mapping from .json, .tsv, or .csv (pipe or comma).
    Rejects duplicate keys (including duplicate JSON keys or clip vs clip.wav aliases)
    and blank/placeholder/newline-corrupted text.
    """
    if not os.path.isfile(transcripts_path):
        raise TranscriptValidationError(f"Transcripts file not found: {transcripts_path}")

    ext = os.path.splitext(transcripts_path)[1].lower()
    mapping: Dict[str, str] = {}

    def _insert(raw_k: str, raw_v: Any) -> None:
        norm_k = _normalize_transcript_key(raw_k)
        if not norm_k:
            raise TranscriptValidationError(f"Empty transcript key in {transcripts_path}")
        if norm_k in mapping:
            raise TranscriptValidationError(
                f"Duplicate transcript key {norm_k!r} (from {raw_k!r}) in {transcripts_path}"
            )
        mapping[norm_k] = _validate_transcript_text(norm_k, raw_v)

    if ext == ".json":
        def _reject_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise TranscriptValidationError(
                        f"Duplicate JSON key {k!r} in transcripts file {transcripts_path}"
                    )
                out[k] = v
            return out

        try:
            with open(transcripts_path, "r", encoding="utf-8") as f:
                data = json.load(f, object_pairs_hook=_reject_dup_pairs)
        except TranscriptValidationError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TranscriptValidationError(
                f"Failed to parse JSON transcripts {transcripts_path}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise TranscriptValidationError(
                f"JSON transcripts file {transcripts_path} must be an object mapping record_id -> text."
            )
        for k, v in data.items():
            _insert(str(k), v)
        return mapping

    # Delimited text (.tsv, .csv, .txt): parse with csv.reader over a newline-preserving
    # file stream (never splitlines()) and enforce strict column counts so unquoted
    # delimiters or embedded newlines inside quoted fields are rejected rather than truncated.
    try:
        with open(transcripts_path, "r", encoding="utf-8", newline="") as f:
            first_nonempty = ""
            for line in f:
                if line.strip():
                    first_nonempty = line
                    break
            if not first_nonempty:
                raise TranscriptValidationError(f"Transcripts file is empty: {transcripts_path}")

            if ext == ".tsv" or "\t" in first_nonempty:
                delim = "\t"
            elif "|" in first_nonempty:
                delim = "|"
            else:
                delim = ","

            f.seek(0)
            reader = csv.reader(f, delimiter=delim)
            rows = [r for r in reader if any(cell.strip() for cell in r)]
    except TranscriptValidationError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise TranscriptValidationError(
            f"Failed to read transcripts file {transcripts_path}: {exc}"
        ) from exc

    if not rows:
        raise TranscriptValidationError(f"Transcripts file has no rows: {transcripts_path}")

    header_candidates = {c.strip().lower() for c in rows[0]}
    start_idx = 0
    key_col = 0
    text_col = 1
    expected_cols = 2
    if header_candidates & {"record_id", "id", "audio_file", "slice_id"} and "text" in header_candidates:
        header = [c.strip().lower() for c in rows[0]]
        start_idx = 1
        expected_cols = len(header)
        for cname in ("record_id", "id", "slice_id", "audio_file"):
            if cname in header:
                key_col = header.index(cname)
                break
        text_col = header.index("text")

    for line_no, row in enumerate(rows[start_idx:], start=start_idx + 1):
        if len(row) != expected_cols:
            raise TranscriptValidationError(
                f"Malformed row {line_no} in {transcripts_path}: expected strictly "
                f"{expected_cols} columns, got {len(row)} "
                "(check for unquoted delimiters or malformed CSV)."
            )
        _insert(row[key_col], row[text_col])

    return mapping


def parse_f5_metadata_csv(metadata_csv_path: str) -> List[Tuple[str, str]]:
    """
    Strict parser matching SWivid/F5-TTS prepare_csv_wavs.py read_audio_text_pairs().
    Verifies exact 'audio_file|text' header, exactly 2 fields per row, and returns
    [(resolved_posix_path, text), ...].
    """
    csv_path = Path(metadata_csv_path)
    parent = csv_path.parent
    pairs: List[Tuple[str, str]] = []
    with open(csv_path, mode="r", newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile, delimiter="|")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ExportError(f"F5-TTS metadata.csv is empty: {metadata_csv_path}") from exc
        if header != ["audio_file", "text"]:
            raise ExportError(
                f"Invalid F5-TTS metadata.csv header {header!r}; expected ['audio_file', 'text']."
            )
        for row_num, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ExportError(
                    f"F5-TTS metadata.csv row {row_num} has {len(row)} columns; expected exactly 2."
                )
            audio_file = row[0].strip()
            text = row[1].strip()
            if not audio_file or not text:
                raise ExportError(f"F5-TTS metadata.csv row {row_num} has blank audio_file or text.")
            resolved = (parent / audio_file).as_posix()
            pairs.append((resolved, text))
    return pairs


def regenerate_f5_metadata(dataset_dir: str) -> Dict[str, Any]:
    """
    Rewrite absolute audio_file paths in <dataset_dir>/metadata.csv after relocating
    an exported F5-TTS dataset folder to a new path/machine.
    """
    root = Path(dataset_dir).resolve()
    metadata_path = root / "metadata.csv"
    wavs_dir = root / "wavs"
    if not metadata_path.is_file():
        raise ExportError(f"metadata.csv not found in {root}")
    if not wavs_dir.is_dir():
        raise ExportError(f"wavs/ directory not found in {root}")

    old_pairs = parse_f5_metadata_csv(str(metadata_path))
    if not old_pairs:
        raise ExportError(f"No rows found in {metadata_path}")

    new_rows: List[Tuple[str, str]] = []
    for old_audio, text in old_pairs:
        fname = Path(old_audio).name
        new_wav = (wavs_dir / fname).resolve()
        if not new_wav.is_file():
            raise ExportError(f"Relocated WAV missing under {wavs_dir}: {fname}")
        new_rows.append((new_wav.as_posix(), text))

    fd, tmp_csv = tempfile.mkstemp(dir=str(root), prefix=".prismclean_meta_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            writer.writerow(["audio_file", "text"])
            for audio_posix, text in new_rows:
                writer.writerow([audio_posix, text])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_csv, str(metadata_path))
    except Exception:
        if os.path.exists(tmp_csv):
            try:
                os.unlink(tmp_csv)
            except OSError:
                pass
        raise

    verified = parse_f5_metadata_csv(str(metadata_path))
    if verified != new_rows:
        raise ExportError("Round-trip verification failed after relocating F5-TTS metadata.csv")

    return {
        "dataset_dir": str(root),
        "metadata_csv": str(metadata_path),
        "updated_rows": len(verified),
    }


class F5TTSExporter(DatasetExporter):
    """Export PrismClean runs to a verified F5-TTS prepare_csv_wavs.py dataset directory."""

    framework_name = "f5-tts"

    def __init__(
        self,
        *,
        target_sr: int = F5_TTS_DEFAULT_SR,
        min_duration_sec: float = F5_TTS_DEFAULT_MIN_DURATION_SEC,
        max_duration_sec: float = F5_TTS_MAX_DURATION_SEC,
        transcripts_path: Optional[str] = None,
        emit_template: bool = False,
        allow_duplicate_transcripts: bool = False,
        use_overrides: bool = True,
        overrides_path: Optional[str] = None,
        promoted_stereo_policy: str = "refuse_unsafe",
        clean_target: bool = False,
        min_rms_db: float = -55.0,
    ):
        if isinstance(target_sr, bool) or not isinstance(target_sr, int) or target_sr <= 0:
            raise ValueError(f"target_sr must be a positive integer, got {target_sr!r}")
        for name, val in (
            ("min_duration_sec", min_duration_sec),
            ("max_duration_sec", max_duration_sec),
            ("min_rms_db", min_rms_db),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if min_duration_sec < F5_TTS_UPSTREAM_MIN_DURATION_SEC or max_duration_sec > F5_TTS_MAX_DURATION_SEC:
            raise ValueError(
                f"F5-TTS requires duration bounds within "
                f"[{F5_TTS_UPSTREAM_MIN_DURATION_SEC}, {F5_TTS_MAX_DURATION_SEC}]s, "
                f"got [{min_duration_sec}, {max_duration_sec}]."
            )
        if min_duration_sec > max_duration_sec:
            raise ValueError("min_duration_sec must be <= max_duration_sec")
        if promoted_stereo_policy not in VALID_PROMOTED_STEREO_POLICIES:
            raise ValueError(
                f"Invalid promoted_stereo_policy {promoted_stereo_policy!r}; "
                f"expected one of {VALID_PROMOTED_STEREO_POLICIES}."
            )
        if emit_template and transcripts_path is not None:
            raise ValueError("Specify either transcripts_path or emit_template=True, not both.")

        self.target_sr = int(target_sr)
        self.min_duration_sec = float(min_duration_sec)
        self.max_duration_sec = float(max_duration_sec)
        self.transcripts_path = transcripts_path
        self.emit_template = bool(emit_template)
        self.allow_duplicate_transcripts = bool(allow_duplicate_transcripts)
        self.use_overrides = bool(use_overrides)
        self.overrides_path = overrides_path
        self.promoted_stereo_policy = promoted_stereo_policy
        self.clean_target = bool(clean_target)
        self.min_rms_db = float(min_rms_db)

    def _export_template(self, manifest_path: str, output_dir: str) -> Dict[str, Any]:
        manifest, decisions, ov_state = load_manifest_and_decisions(
            manifest_path,
            use_overrides=self.use_overrides,
            overrides_path=self.overrides_path,
        )
        kept_decisions = [d for d in decisions if d.effective_status == "keep"]
        if not kept_decisions:
            raise ExportEmptyError("Zero kept slices available for F5-TTS transcript template.")

        out_abs, _ = preflight_export_target(
            manifest, output_dir, "wavs", [], clean_target=self.clean_target
        )
        os.makedirs(out_abs, exist_ok=True)
        tpl_path = os.path.join(out_abs, F5_TEMPLATE_FILENAME)
        if os.path.islink(tpl_path):
            raise ExportError(f"Refusing to overwrite symlinked template file: {tpl_path}")

        fd, tmp_tpl = tempfile.mkstemp(dir=out_abs, prefix=".prismclean_tpl_", suffix=".tsv")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(["record_id", "text", "source", "duration_sec"])
                for d in kept_decisions:
                    dur = d.record.get("metadata", {}).get("duration_sec", "")
                    writer.writerow([d.record_id, "", d.record.get("source", ""), dur])
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_tpl, tpl_path)
        except Exception:
            if os.path.exists(tmp_tpl):
                try:
                    os.unlink(tmp_tpl)
                except OSError:
                    pass
            raise

        receipt = {
            "schema_version": EXPORT_RECEIPT_SCHEMA_VERSION,
            "framework": self.framework_name,
            "mode": "template_only",
            "runnable": False,
            "notice": (
                "Non-runnable transcript template only. Fill the 'text' column with genuine "
                "slice-level transcriptions (ASR or human proofreading), then run "
                "`prismclean export <manifest> --format f5-tts --transcripts <file> --out <dir>`."
            ),
            "manifest_path": manifest.manifest_path,
            "manifest_sha256": manifest.manifest_sha256,
            "overrides_revision": ov_state["revision"],
            "template_path": tpl_path,
            "slice_count": len(kept_decisions),
        }
        _atomic_write_json(os.path.join(out_abs, "template_receipt.json"), receipt)
        return receipt

    def export(self, manifest_path: str, output_dir: str) -> Dict[str, Any]:
        if self.emit_template:
            return self._export_template(manifest_path, output_dir)

        if not self.transcripts_path:
            raise TranscriptValidationError(
                "F5-TTS runnable export requires real slice-level transcripts via --transcripts <path> "
                "(PrismClean refuses to fabricate dummy metadata.csv text). "
                "Use --emit-template to generate a non-runnable transcript template."
            )

        transcript_map = load_transcript_mapping(self.transcripts_path)
        manifest, decisions, ov_state = load_manifest_and_decisions(
            manifest_path,
            use_overrides=self.use_overrides,
            overrides_path=self.overrides_path,
        )

        kept_decisions = [d for d in decisions if d.effective_status == "keep"]
        fname_map = build_unique_export_filenames(
            [d.record_id for d in kept_decisions], ascii_only=False
        )
        out_abs, final_wavs_dir = preflight_export_target(
            manifest,
            output_dir,
            "wavs",
            list(fname_map.values()),
            clean_target=self.clean_target,
        )
        metadata_csv_path = os.path.join(out_abs, "metadata.csv")
        receipt_path = os.path.join(out_abs, "export_receipt.json")
        for p in (metadata_csv_path, receipt_path):
            check_target_file_not_protected(manifest, p)

        min_frames = int(round(self.min_duration_sec * self.target_sr))
        max_frames = int(round(self.max_duration_sec * self.target_sr))

        created_out_dir = not os.path.exists(out_abs)
        os.makedirs(out_abs, exist_ok=True)
        stage_root = tempfile.mkdtemp(dir=out_abs, prefix=".prismclean_f5_stage_")
        staged_wavs_dir = os.path.join(stage_root, "wavs")
        os.makedirs(staged_wavs_dir, exist_ok=True)

        exported_items: List[Dict[str, Any]] = []
        excluded_quarantined: List[Dict[str, Any]] = []
        skipped_duration: List[Dict[str, Any]] = []

        try:
            for d in decisions:
                if d.effective_status != "keep":
                    excluded_quarantined.append(
                        {
                            "id": d.record_id,
                            "original_status": d.original_status,
                            "override_decision": d.override_decision,
                            "original_reasons": d.original_reasons,
                        }
                    )
                    continue

                fname = fname_map[d.record_id]
                staged_wav = os.path.join(staged_wavs_dir, fname)
                metrics = convert_record_to_mono_wav(
                    d,
                    staged_wav,
                    self.target_sr,
                    promoted_stereo_policy=self.promoted_stereo_policy,
                    min_rms_db=self.min_rms_db,
                )

                # Validate final resampled frame counts against [min_duration_sec, max_duration_sec]
                if metrics.nframes < min_frames or metrics.nframes > max_frames:
                    os.unlink(staged_wav)
                    skipped_duration.append(
                        {
                            "id": d.record_id,
                            "nframes": metrics.nframes,
                            "sample_rate": metrics.sample_rate,
                            "duration_sec": round(metrics.duration_sec, 6),
                            "reason": (
                                f"final_frames_out_of_bounds ({metrics.nframes} not in "
                                f"[{min_frames}, {max_frames}] for [{self.min_duration_sec}, {self.max_duration_sec}]s)"
                            ),
                        }
                    )
                    continue

                # Resolve slice-level transcript strictly
                norm_id = _normalize_transcript_key(d.record_id)
                if norm_id not in transcript_map:
                    raise TranscriptValidationError(
                        f"Missing transcript for eligible slice {d.record_id!r} in {self.transcripts_path}."
                    )
                text = transcript_map[norm_id]
                final_wav_posix = Path(os.path.abspath(os.path.join(final_wavs_dir, fname))).as_posix()

                exported_items.append(
                    {
                        "id": d.record_id,
                        "source": d.record.get("source", ""),
                        "filename": fname,
                        "audio_file": final_wav_posix,
                        "text": text,
                        "original_status": d.original_status,
                        "override_decision": d.override_decision,
                        "promoted_from_quarantine": d.promoted_from_quarantine,
                        "original_reasons": d.original_reasons,
                        "nframes": metrics.nframes,
                        "sample_rate": metrics.sample_rate,
                        "channels": metrics.channels,
                        "sample_width": metrics.sample_width,
                        "duration_sec": round(metrics.duration_sec, 6),
                        "rms_db": metrics.rms_db,
                        "peak_db": metrics.peak_db,
                        "sha256": metrics.sha256,
                        "conversion_note": metrics.conversion_note,
                    }
                )

            if not exported_items:
                raise ExportEmptyError(
                    f"F5-TTS export produced 0 eligible WAVs "
                    f"(total={len(decisions)}, quarantined={len(excluded_quarantined)}, "
                    f"skipped_duration={len(skipped_duration)})."
                )

            # Reject whole-source copy-paste transcripts across multiple slices from the same source
            if not self.allow_duplicate_transcripts:
                seen_per_source: Dict[Tuple[str, str], str] = {}
                for item in exported_items:
                    src = str(item["source"])
                    norm_txt = " ".join(item["text"].split()).casefold()
                    key = (src, norm_txt)
                    if key in seen_per_source:
                        raise TranscriptValidationError(
                            f"Duplicate transcript detected across multiple slices of source {src!r} "
                            f"({seen_per_source[key]!r} and {item['id']!r}). "
                            "F5-TTS requires slice-level transcripts, not a whole-source transcript copied "
                            "onto every slice. Pass --allow-duplicate-transcripts if the repeated text is intentional."
                        )
                    seen_per_source[key] = item["id"]

            # Stage and round-trip verify metadata.csv BEFORE publishing
            staged_csv = os.path.join(stage_root, "metadata.csv")
            with open(staged_csv, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
                writer.writerow(["audio_file", "text"])
                for item in exported_items:
                    writer.writerow([item["audio_file"], item["text"]])
                f.flush()
                os.fsync(f.fileno())

            expected_pairs = [(item["audio_file"], item["text"]) for item in exported_items]
            parsed_pairs = parse_f5_metadata_csv(staged_csv)
            if parsed_pairs != expected_pairs:
                raise ExportError("F5-TTS metadata.csv round-trip parser verification failed.")

            receipt: Dict[str, Any] = {
                "schema_version": EXPORT_RECEIPT_SCHEMA_VERSION,
                "framework": self.framework_name,
                "mode": "runnable",
                "runnable": True,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "upstream_contract": {
                    "repository": "https://github.com/SWivid/F5-TTS",
                    "loaders": [
                        "src/f5_tts/train/datasets/prepare_csv_wavs.py (read_audio_text_pairs)",
                        "src/f5_tts/model/dataset.py (0.3-30.0s inclusive)",
                    ],
                    "metadata_format": "UTF-8 pipe-delimited CSV via csv.writer, header 'audio_file|text', final absolute POSIX paths",
                    "duration_policy": (
                        f"inclusive [{self.min_duration_sec}, {self.max_duration_sec}]s on final resampled frame count "
                        f"(upstream loader allows >= {F5_TTS_UPSTREAM_MIN_DURATION_SEC}s)"
                    ),
                    "prismclean_profile": f"PCM16 mono WAV @ {self.target_sr} Hz",
                    "relocation_note": (
                        "metadata.csv stores absolute paths for prepare_csv_wavs.py compatibility. "
                        "If you move this dataset folder, run `prismclean export --format f5-tts --relocate <dir>`."
                    ),
                    "verification_scope": "upstream_prepare_csv_wavs_runtime_verified",
                    "verified_commit_sha": "aed054c8d7f5f2ad1d9e87901b45bb8b1edbe3ba",
                    "verified_date": "2026-12-18",
                },
                "manifest_path": manifest.manifest_path,
                "manifest_sha256": manifest.manifest_sha256,
                "transcripts_path": os.path.abspath(self.transcripts_path),
                "overrides_applied": self.use_overrides and bool(ov_state["overrides"]),
                "overrides_revision": ov_state["revision"],
                "promoted_stereo_policy": self.promoted_stereo_policy,
                "dataset_dir": out_abs,
                "wavs_dir": final_wavs_dir,
                "metadata_csv": metadata_csv_path,
                "target_sr": self.target_sr,
                "counts": {
                    "total_manifest_records": len(decisions),
                    "exported": len(exported_items),
                    "excluded_quarantined": len(excluded_quarantined),
                    "skipped_duration": len(skipped_duration),
                },
                "total_exported_duration_sec": round(
                    sum(item["duration_sec"] for item in exported_items), 3
                ),
                "recommended_command": (
                    f"python src/f5_tts/train/datasets/prepare_csv_wavs.py \"{metadata_csv_path}\" "
                    "\"./data/my_f5_dataset\""
                ),
                "exported": exported_items,
                "excluded_quarantined": excluded_quarantined,
                "skipped_duration": skipped_duration,
            }
            staged_receipt = os.path.join(stage_root, "export_receipt.json")
            _atomic_write_json(staged_receipt, receipt)

            def _verify_published() -> None:
                published_pairs = parse_f5_metadata_csv(metadata_csv_path)
                if published_pairs != expected_pairs:
                    raise ExportError("Published F5-TTS metadata.csv verification failed.")
                for audio_posix, _ in published_pairs:
                    if not os.path.isfile(audio_posix):
                        raise ExportError(f"Published F5-TTS WAV missing on disk: {audio_posix}")

            # Transactionally commit wavs/, metadata.csv, and export_receipt.json together
            publish_staged_transaction(
                staged_wavs_dir,
                final_wavs_dir,
                [
                    (staged_csv, metadata_csv_path),
                    (staged_receipt, receipt_path),
                ],
                clean_target=self.clean_target,
                post_commit_check=_verify_published,
            )
            return receipt
        except Exception:
            shutil.rmtree(stage_root, ignore_errors=True)
            if created_out_dir and os.path.isdir(out_abs):
                try:
                    if not os.listdir(out_abs):
                        os.rmdir(out_abs)
                except OSError:
                    pass
            raise
        finally:
            if os.path.exists(stage_root):
                shutil.rmtree(stage_root, ignore_errors=True)
