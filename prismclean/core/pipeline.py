"""
Pluggable dataset quality-gate pipeline engine.

Any data domain implements DatasetAdapter and inherits PrismCleanNet
self-supervised scoring, explainable quarantine decisions, transparent
threshold serialization, model persistence, and HTML diagnostics reporting.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np

from prismclean.core.model import PrismCleanNet, ScoreOutput
from prismclean.core.review import (
    _fs_key,
    assert_non_destructive_output_file,
    is_path_within,
)


@dataclass
class DataRecord:
    """Universal unit of cleaning (e.g. one audio slice)."""
    record_id: str
    source: str
    features: Dict[str, float]
    payload: Any = None
    hard_flags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CleanDecision:
    record: DataRecord
    status: str  # "clean" | "repaired" | "quarantine"
    quality_score: float
    anomaly_score: float
    reasons: List[str]
    repair_notes: List[str] = field(default_factory=list)
    output_path: Optional[str] = None


@dataclass
class PipelineSummary:
    domain: str
    total_records: int
    clean_count: int
    quarantine_count: int
    mean_quality: float
    kept_mean_quality: float
    model_loss_start: float
    model_loss_end: float
    decisions: List[CleanDecision]
    extra: Dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Abstract adapter interface keeping PrismClean cleanly extensible."""

    domain_name: str = "generic"

    @abstractmethod
    def feature_spec(self) -> List[Tuple[str, str, float]]:
        """Return list of (feature_key, human_label, importance_weight)."""

    @abstractmethod
    def extract(self, input_path: str) -> List[DataRecord]:
        """Load raw files and return a list of DataRecords with extracted quality features."""

    def prepare(self) -> None:
        """Optional pre-flight check invoked before creating output directories."""
        return None

    def describe_config(self) -> Dict[str, Any]:
        """Return transparent thresholds, formulas, and limitations for manifest persistence."""
        return {}

    def repair_and_export(
        self,
        decisions: List[CleanDecision],
        output_dir: str,
    ) -> Dict[str, Any]:
        """Repair clean/fixable records and export cleaned + quarantined outputs."""
        return {}


class PrismCleanPipeline:
    """Orchestrator tying any DatasetAdapter to PrismCleanNet."""

    def __init__(
        self,
        adapter: DatasetAdapter,
        model: Optional[PrismCleanNet] = None,
        min_quality: float = 48.0,
    ):
        if isinstance(min_quality, bool) or not math.isfinite(float(min_quality)) or not (0.0 <= min_quality <= 100.0):
            raise ValueError(f"min_quality must be a finite number in [0.0, 100.0], got {min_quality!r}")
        self.adapter = adapter
        self.model = model or PrismCleanNet()
        self.min_quality = min_quality

    def run(self, input_path: str, output_dir: str) -> PipelineSummary:
        self.adapter.prepare()
        records = self.adapter.extract(input_path)
        if len(records) < 4:
            raise RuntimeError(
                f"Extracted only {len(records)} records from {input_path}; "
                "need at least 4 to learn a clean manifold."
            )

        out_abs = os.path.abspath(output_dir)
        model_path = os.path.join(out_abs, f"prismclean_{self.adapter.domain_name}.npz")
        manifest_path = os.path.join(out_abs, "manifest.json")
        report_path_default = os.path.join(out_abs, "report.html")

        # Non-destructive pre-flight guard for ALL run-level non-WAV destinations
        # BEFORE creating/modifying anything on disk (P0 hardlink/symlink protection).
        source_keys = set()
        source_inodes = set()
        for rec in records:
            src = rec.metadata.get("source_path")
            if isinstance(src, str) and src:
                src_real = os.path.realpath(src)
                source_keys.add(_fs_key(src_real))
                if os.path.exists(src_real):
                    st = os.stat(src_real)
                    source_inodes.add((st.st_dev, st.st_ino))

        if os.path.islink(out_abs):
            raise ValueError(f"Refusing to write into symlinked output directory: {out_abs}")
        for dest in (manifest_path, model_path, report_path_default):
            assert_non_destructive_output_file(dest, source_keys, source_inodes)

        spec = self.adapter.feature_spec()
        keys = [k for k, _, _ in spec]
        labels = {k: lbl for k, lbl, _ in spec}
        weights = np.array([w for _, _, w in spec], dtype=np.float64)

        X = np.array([[r.features[k] for k in keys] for r in records], dtype=np.float64)

        self.model.fit(X, feature_names=keys)
        scores: ScoreOutput = self.model.score(X, feature_weights=weights)

        decisions: List[CleanDecision] = []
        for idx, rec in enumerate(records):
            q = float(scores.quality_scores[idx])
            a = float(scores.anomaly_scores[idx])

            reasons: List[str] = list(rec.hard_flags)
            for feat_key, share in scores.top_reasons[idx]:
                lbl = labels.get(feat_key, feat_key)
                if a > scores.threshold or q < self.min_quality:
                    reasons.append(f"{lbl}偏离 ({share * 100:.0f}%)")

            is_bad = bool(rec.hard_flags) or (q < self.min_quality) or (a > scores.threshold)
            status = "quarantine" if is_bad else "clean"

            decisions.append(
                CleanDecision(
                    record=rec,
                    status=status,
                    quality_score=q,
                    anomaly_score=a,
                    reasons=reasons,
                )
            )

        extra = self.adapter.repair_and_export(decisions, out_abs)
        os.makedirs(out_abs, exist_ok=True)
        self.model.save(model_path)

        kept = [d for d in decisions if d.status != "quarantine"]
        quarantined = [d for d in decisions if d.status == "quarantine"]

        loss_start = self.model.train_history_[0] if self.model.train_history_ else 0.0
        loss_end = self.model.train_history_[-1] if self.model.train_history_ else 0.0

        summary = PipelineSummary(
            domain=self.adapter.domain_name,
            total_records=len(decisions),
            clean_count=len(kept),
            quarantine_count=len(quarantined),
            mean_quality=float(np.mean([d.quality_score for d in decisions])),
            kept_mean_quality=float(np.mean([d.quality_score for d in kept])) if kept else 0.0,
            model_loss_start=loss_start,
            model_loss_end=loss_end,
            decisions=decisions,
            extra={**extra, "model_weights": model_path},
        )

        def _rel_artifact(out_p: Optional[str]) -> Optional[str]:
            if not out_p:
                return None
            abs_p = os.path.abspath(out_p)
            if is_path_within(abs_p, out_abs):
                return Path(os.path.relpath(abs_p, out_abs)).as_posix()
            return None

        manifest_payload = {
            "domain": summary.domain,
            "input_root": os.path.abspath(input_path),
            "total_records": summary.total_records,
            "clean_count": summary.clean_count,
            "quarantine_count": summary.quarantine_count,
            "mean_quality": round(summary.mean_quality, 2),
            "kept_mean_quality": round(summary.kept_mean_quality, 2),
            "min_quality_threshold": self.min_quality,
            "anomaly_threshold": round(float(scores.threshold), 4),
            "model_loss": {
                "start": round(summary.model_loss_start, 5),
                "end": round(summary.model_loss_end, 5),
            },
            "adapter_config": self.adapter.describe_config(),
            "extra": summary.extra,
            "records": [
                {
                    "id": d.record.record_id,
                    "source": d.record.source,
                    "status": d.status,
                    "quality_score": round(d.quality_score, 2),
                    "anomaly_score": round(d.anomaly_score, 4),
                    "reasons": d.reasons,
                    "repair_notes": d.repair_notes,
                    "output_path": os.path.abspath(d.output_path) if d.output_path else None,
                    "artifact_relpath": _rel_artifact(d.output_path),
                    "metadata": d.record.metadata,
                    "features": {k: round(v, 4) for k, v in d.record.features.items()},
                }
                for d in decisions
            ],
        }

        fd, tmp_manifest = tempfile.mkstemp(dir=out_abs, prefix=".prismclean_manifest_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest_payload, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_manifest, manifest_path)
        except Exception:
            if os.path.exists(tmp_manifest):
                try:
                    os.unlink(tmp_manifest)
                except OSError:
                    pass
            raise

        return summary
