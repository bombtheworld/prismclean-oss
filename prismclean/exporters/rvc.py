"""
Verified exporter for RVC (Retrieval-based-Voice-Conversion-WebUI).

Upstream contract (source-inspected):
- Repo: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- Loader: train/preprocess.py & infer/modules/train/preprocess.py (PreProcess.pipeline_mp_inp_dir)
- Ingestion rules:
  * Enumerates os.listdir(inp_root) NON-recursively WITHOUT audio extension filtering.
    Therefore <output_dir>/trainset/ MUST contain ONLY flat .wav files (zero subdirs,
    zero dotfiles like .DS_Store / ._*, zero JSON/TXT files).
  * Supported RVC training sample rate profiles: 32000, 40000, or 48000 Hz.
  * PrismClean enforces ASCII-safe deterministic flat filenames to prevent
    cross-platform ffmpeg/multiprocessing path failures in RVC preprocess.py.
  * export_receipt.json is written strictly OUTSIDE trainset/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional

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


RVC_SUPPORTED_SR = (32000, 40000, 48000)


class RVCExporter(DatasetExporter):
    """Export PrismClean runs to a strict flat RVC preprocess.py trainset directory."""

    framework_name = "rvc"

    def __init__(
        self,
        *,
        target_sr: int = 40000,
        min_duration_sec: float = 0.5,
        use_overrides: bool = True,
        overrides_path: Optional[str] = None,
        promoted_stereo_policy: str = "refuse_unsafe",
        clean_target: bool = False,
        min_rms_db: float = -55.0,
    ):
        if isinstance(target_sr, bool) or target_sr not in RVC_SUPPORTED_SR:
            raise ValueError(
                f"RVC exporter supports target_sr in {RVC_SUPPORTED_SR}, got {target_sr!r}"
            )
        for name, val in (("min_duration_sec", min_duration_sec), ("min_rms_db", min_rms_db)):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if min_duration_sec <= 0.0:
            raise ValueError(f"min_duration_sec must be > 0, got {min_duration_sec!r}")
        if promoted_stereo_policy not in VALID_PROMOTED_STEREO_POLICIES:
            raise ValueError(
                f"Invalid promoted_stereo_policy {promoted_stereo_policy!r}; "
                f"expected one of {VALID_PROMOTED_STEREO_POLICIES}."
            )

        self.target_sr = int(target_sr)
        self.min_duration_sec = float(min_duration_sec)
        self.use_overrides = bool(use_overrides)
        self.overrides_path = overrides_path
        self.promoted_stereo_policy = promoted_stereo_policy
        self.clean_target = bool(clean_target)
        self.min_rms_db = float(min_rms_db)

    def export(self, manifest_path: str, output_dir: str) -> Dict[str, Any]:
        manifest, decisions, ov_state = load_manifest_and_decisions(
            manifest_path,
            use_overrides=self.use_overrides,
            overrides_path=self.overrides_path,
        )

        kept_decisions = [d for d in decisions if d.effective_status == "keep"]
        fname_map = build_unique_export_filenames(
            [d.record_id for d in kept_decisions], ascii_only=True
        )
        out_abs, final_trainset_dir = preflight_export_target(
            manifest,
            output_dir,
            "trainset",
            list(fname_map.values()),
            clean_target=self.clean_target,
            strict_flat_audio_dir=True,
        )
        receipt_path = os.path.join(out_abs, "export_receipt.json")
        check_target_file_not_protected(manifest, receipt_path)

        min_frames = int(round(self.min_duration_sec * self.target_sr))

        created_out_dir = not os.path.exists(out_abs)
        os.makedirs(out_abs, exist_ok=True)
        stage_root = tempfile.mkdtemp(dir=out_abs, prefix=".prismclean_rvc_stage_")
        staged_trainset_dir = os.path.join(stage_root, "trainset")
        os.makedirs(staged_trainset_dir, exist_ok=True)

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
                staged_wav = os.path.join(staged_trainset_dir, fname)
                metrics = convert_record_to_mono_wav(
                    d,
                    staged_wav,
                    self.target_sr,
                    promoted_stereo_policy=self.promoted_stereo_policy,
                    min_rms_db=self.min_rms_db,
                )

                if metrics.nframes < min_frames:
                    os.unlink(staged_wav)
                    skipped_duration.append(
                        {
                            "id": d.record_id,
                            "nframes": metrics.nframes,
                            "sample_rate": metrics.sample_rate,
                            "duration_sec": round(metrics.duration_sec, 6),
                            "reason": (
                                f"shorter_than_min_duration ({metrics.nframes} < {min_frames} "
                                f"for {self.min_duration_sec}s)"
                            ),
                        }
                    )
                    continue

                exported_items.append(
                    {
                        "id": d.record_id,
                        "filename": fname,
                        "path": os.path.join(final_trainset_dir, fname),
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
                    f"RVC export produced 0 eligible WAVs "
                    f"(total={len(decisions)}, quarantined={len(excluded_quarantined)}, "
                    f"skipped_duration={len(skipped_duration)})."
                )

            # Verify staged trainset contains ONLY flat regular .wav files (zero dotfiles/subdirs)
            for entry in os.listdir(staged_trainset_dir):
                full = os.path.join(staged_trainset_dir, entry)
                if entry.startswith(".") or not entry.lower().endswith(".wav") or not os.path.isfile(full):
                    raise ExportError(
                        f"RVC flat trainset invariant violated by unexpected entry: {entry!r}"
                    )

            receipt: Dict[str, Any] = {
                "schema_version": EXPORT_RECEIPT_SCHEMA_VERSION,
                "framework": self.framework_name,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "upstream_contract": {
                    "repository": "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
                    "loader": "train/preprocess.py (python -m train.preprocess)",
                    "directory_policy": "strict flat directory containing ONLY ASCII-safe .wav files (zero hidden/non-audio files)",
                    "prismclean_profile": f"PCM16 mono WAV @ {self.target_sr} Hz",
                    "verification_scope": "upstream_preprocess_runtime_verified",
                    "verified_commit_sha": "81eed5e8f68b6bed1789f682fe78cdd324495afc",
                    "verified_date": "2026-12-18",
                },
                "manifest_path": manifest.manifest_path,
                "manifest_sha256": manifest.manifest_sha256,
                "overrides_applied": self.use_overrides and bool(ov_state["overrides"]),
                "overrides_revision": ov_state["revision"],
                "promoted_stereo_policy": self.promoted_stereo_policy,
                "trainset_dir": final_trainset_dir,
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
                    f"python -m train.preprocess \"{final_trainset_dir}\" "
                    f"{self.target_sr} 4 \"logs/my_experiment\" False 3.0"
                ),
                "exported": exported_items,
                "excluded_quarantined": excluded_quarantined,
                "skipped_duration": skipped_duration,
            }
            staged_receipt = os.path.join(stage_root, "export_receipt.json")
            _atomic_write_json(staged_receipt, receipt)

            publish_staged_transaction(
                staged_trainset_dir,
                final_trainset_dir,
                [(staged_receipt, receipt_path)],
                clean_target=self.clean_target,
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
