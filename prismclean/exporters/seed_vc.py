"""
Verified exporter for Seed-VC (Plachtaa/seed-vc).

Upstream contract (source-inspected):
- Repo: https://github.com/Plachtaa/seed-vc
- Loader: data/ft_dataset.py (FT_Dataset)
- Ingestion rules:
  * Recursively discovers supported audio files under --dataset-dir.
  * Decodes at configured sample rate and enforces duration inclusively in [1.0, 30.0]s.
  * PrismClean supported output profiles: PCM16 mono WAV at 22050 Hz (speech VC)
    or 44100 Hz (singing / f0 VC).
  * Rejects empty exports and writes export_receipt.json outside dataset/.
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


SEED_VC_SUPPORTED_SR = (22050, 44100)
SEED_VC_MIN_DURATION_SEC = 1.0
SEED_VC_MAX_DURATION_SEC = 30.0


class SeedVCExporter(DatasetExporter):
    """Export PrismClean runs to a verified Seed-VC fine-tuning dataset directory."""

    framework_name = "seed-vc"

    def __init__(
        self,
        *,
        target_sr: int = 44100,
        min_duration_sec: float = SEED_VC_MIN_DURATION_SEC,
        max_duration_sec: float = SEED_VC_MAX_DURATION_SEC,
        use_overrides: bool = True,
        overrides_path: Optional[str] = None,
        promoted_stereo_policy: str = "refuse_unsafe",
        clean_target: bool = False,
        min_rms_db: float = -55.0,
    ):
        if isinstance(target_sr, bool) or target_sr not in SEED_VC_SUPPORTED_SR:
            raise ValueError(
                f"Seed-VC exporter supports target_sr in {SEED_VC_SUPPORTED_SR}, got {target_sr!r}"
            )
        for name, val in (
            ("min_duration_sec", min_duration_sec),
            ("max_duration_sec", max_duration_sec),
            ("min_rms_db", min_rms_db),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if min_duration_sec < SEED_VC_MIN_DURATION_SEC or max_duration_sec > SEED_VC_MAX_DURATION_SEC:
            raise ValueError(
                f"Seed-VC requires duration bounds within [{SEED_VC_MIN_DURATION_SEC}, {SEED_VC_MAX_DURATION_SEC}]s, "
                f"got [{min_duration_sec}, {max_duration_sec}]."
            )
        if min_duration_sec > max_duration_sec:
            raise ValueError("min_duration_sec must be <= max_duration_sec")
        if promoted_stereo_policy not in VALID_PROMOTED_STEREO_POLICIES:
            raise ValueError(
                f"Invalid promoted_stereo_policy {promoted_stereo_policy!r}; "
                f"expected one of {VALID_PROMOTED_STEREO_POLICIES}."
            )

        self.target_sr = int(target_sr)
        self.min_duration_sec = float(min_duration_sec)
        self.max_duration_sec = float(max_duration_sec)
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
            [d.record_id for d in kept_decisions], ascii_only=False
        )
        out_abs, final_dataset_dir = preflight_export_target(
            manifest,
            output_dir,
            "dataset",
            list(fname_map.values()),
            clean_target=self.clean_target,
        )
        receipt_path = os.path.join(out_abs, "export_receipt.json")
        check_target_file_not_protected(manifest, receipt_path)

        min_frames = int(round(self.min_duration_sec * self.target_sr))
        max_frames = int(round(self.max_duration_sec * self.target_sr))

        created_out_dir = not os.path.exists(out_abs)
        os.makedirs(out_abs, exist_ok=True)
        stage_root = tempfile.mkdtemp(dir=out_abs, prefix=".prismclean_seedvc_stage_")
        staged_dataset_dir = os.path.join(stage_root, "dataset")
        os.makedirs(staged_dataset_dir, exist_ok=True)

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
                staged_wav = os.path.join(staged_dataset_dir, fname)
                metrics = convert_record_to_mono_wav(
                    d,
                    staged_wav,
                    self.target_sr,
                    promoted_stereo_policy=self.promoted_stereo_policy,
                    min_rms_db=self.min_rms_db,
                )

                # Inclusive final-frame-count check matching Seed-VC FT_Dataset [1.0s, 30.0s]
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

                exported_items.append(
                    {
                        "id": d.record_id,
                        "filename": fname,
                        "path": os.path.join(final_dataset_dir, fname),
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
                    f"Seed-VC export produced 0 eligible WAVs "
                    f"(total={len(decisions)}, quarantined={len(excluded_quarantined)}, "
                    f"skipped_duration={len(skipped_duration)})."
                )

            receipt: Dict[str, Any] = {
                "schema_version": EXPORT_RECEIPT_SCHEMA_VERSION,
                "framework": self.framework_name,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "upstream_contract": {
                    "repository": "https://github.com/Plachtaa/seed-vc",
                    "loader": "data/ft_dataset.py (FT_Dataset)",
                    "duration_policy": f"inclusive [{self.min_duration_sec}, {self.max_duration_sec}]s on final decoded frame count",
                    "prismclean_profile": f"PCM16 mono WAV @ {self.target_sr} Hz",
                    "verification_scope": "upstream_loader_and_finetune_runtime_verified",
                    "verified_commit_sha": "51383efd921027683c89e5348211d93ff12ac2a8",
                    "verified_date": "2026-12-18",
                },
                "manifest_path": manifest.manifest_path,
                "manifest_sha256": manifest.manifest_sha256,
                "overrides_applied": self.use_overrides and bool(ov_state["overrides"]),
                "overrides_revision": ov_state["revision"],
                "promoted_stereo_policy": self.promoted_stereo_policy,
                "dataset_dir": final_dataset_dir,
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
                    f"python train.py --config <preset_yaml> --dataset-dir \"{final_dataset_dir}\" "
                    "--run-name my_speaker"
                ),
                "exported": exported_items,
                "excluded_quarantined": excluded_quarantined,
                "skipped_duration": skipped_duration,
            }
            staged_receipt = os.path.join(stage_root, "export_receipt.json")
            _atomic_write_json(staged_receipt, receipt)

            publish_staged_transaction(
                staged_dataset_dir,
                final_dataset_dir,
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
