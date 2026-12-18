"""
Verified dataset exporters for external voice training frameworks.

Supported individually verified exporters (Phase 2):
- seed-vc : Plachtaa/seed-vc (data/ft_dataset.py FT_Dataset)
- rvc     : RVC-Project/Retrieval-based-Voice-Conversion-WebUI (train/preprocess.py)
- f5-tts  : SWivid/F5-TTS (src/f5_tts/train/datasets/prepare_csv_wavs.py & model/dataset.py)
"""

from __future__ import annotations

from typing import Dict, List, Type

from prismclean.exporters.base import (
    AudioConversionError,
    AudioValidationError,
    DatasetExporter,
    ExportEmptyError,
    ExportError,
    VALID_PROMOTED_STEREO_POLICIES,
    ValidatedWavMetrics,
)
from prismclean.exporters.f5_tts import (
    F5_TEMPLATE_FILENAME,
    F5TTSExporter,
    TranscriptValidationError,
    load_transcript_mapping,
    parse_f5_metadata_csv,
    regenerate_f5_metadata,
)
from prismclean.exporters.rvc import RVC_SUPPORTED_SR, RVCExporter
from prismclean.exporters.seed_vc import SEED_VC_SUPPORTED_SR, SeedVCExporter


EXPORTER_REGISTRY: Dict[str, Type[DatasetExporter]] = {
    "seed-vc": SeedVCExporter,
    "rvc": RVCExporter,
    "f5-tts": F5TTSExporter,
}


def list_exporters() -> List[str]:
    return sorted(EXPORTER_REGISTRY.keys())


def get_exporter_class(framework: str) -> Type[DatasetExporter]:
    key = framework.strip().lower()
    if key not in EXPORTER_REGISTRY:
        raise ValueError(
            f"Unknown exporter framework {framework!r}. Available: {', '.join(list_exporters())}"
        )
    return EXPORTER_REGISTRY[key]


__all__ = [
    "AudioConversionError",
    "AudioValidationError",
    "DatasetExporter",
    "EXPORTER_REGISTRY",
    "ExportEmptyError",
    "ExportError",
    "F5TTSExporter",
    "F5_TEMPLATE_FILENAME",
    "RVCExporter",
    "RVC_SUPPORTED_SR",
    "SEED_VC_SUPPORTED_SR",
    "SeedVCExporter",
    "TranscriptValidationError",
    "VALID_PROMOTED_STEREO_POLICIES",
    "ValidatedWavMetrics",
    "get_exporter_class",
    "list_exporters",
    "load_transcript_mapping",
    "parse_f5_metadata_csv",
    "regenerate_f5_metadata",
]
