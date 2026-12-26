"""PrismClean: Lightweight Voice Training Data Quality Gate & Non-Destructive Auto-Cutter."""

from prismclean.core.model import PrismCleanNet, RobustScaler, ScoreOutput
from prismclean.core.pipeline import (
    CleanDecision,
    DataRecord,
    DatasetAdapter,
    PipelineSummary,
    PrismCleanPipeline,
)
from prismclean.core.review import (
    EffectiveRecordDecision,
    ManifestError,
    ReviewConflictError,
    ReviewOverrideError,
    ReviewOverrideStore,
    ValidatedManifest,
    load_and_validate_manifest,
    resolve_effective_decisions,
)
from prismclean.core.speaker import (
    CallableSpeakerEmbedder,
    EmbeddingResult,
    MfccTimbreEmbedder,
    ResemblyzerEmbedder,
    SpeakerBackendInitError,
    SpeakerBackendUnavailableError,
    SpeakerConsistencyResult,
    SpeakerEmbedder,
    SpeechBrainEmbedder,
    create_speaker_embedder,
    list_speaker_backends,
    register_speaker_backend,
    score_speaker_consistency,
)
from prismclean.adapters.audio import AudioVocalAdapter
from prismclean.exporters import (
    DatasetExporter,
    F5TTSExporter,
    RVCExporter,
    SeedVCExporter,
    list_exporters,
    regenerate_f5_metadata,
)
from prismclean.studio import create_studio_server, run_studio

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AudioVocalAdapter",
    "CallableSpeakerEmbedder",
    "CleanDecision",
    "DataRecord",
    "DatasetAdapter",
    "DatasetExporter",
    "EffectiveRecordDecision",
    "EmbeddingResult",
    "F5TTSExporter",
    "ManifestError",
    "MfccTimbreEmbedder",
    "PipelineSummary",
    "PrismCleanNet",
    "PrismCleanPipeline",
    "RVCExporter",
    "ResemblyzerEmbedder",
    "ReviewConflictError",
    "ReviewOverrideError",
    "ReviewOverrideStore",
    "RobustScaler",
    "ScoreOutput",
    "SeedVCExporter",
    "SpeakerBackendInitError",
    "SpeakerBackendUnavailableError",
    "SpeakerConsistencyResult",
    "SpeakerEmbedder",
    "SpeechBrainEmbedder",
    "ValidatedManifest",
    "create_speaker_embedder",
    "create_studio_server",
    "list_exporters",
    "list_speaker_backends",
    "load_and_validate_manifest",
    "regenerate_f5_metadata",
    "register_speaker_backend",
    "resolve_effective_decisions",
    "run_studio",
    "score_speaker_consistency",
]
