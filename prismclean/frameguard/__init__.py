"""
PrismClean-FrameGuard v2.0 shared pure-NumPy contract, 50 Hz physics feature
extractor, and risk-controlled vocal boundary decoder.

Zero mandatory heavy ML dependencies (pure Python + NumPy only) so PrismClean's
core package remains lightweight while sharing bit-identical alignment and
feature extraction between Colab GPU training and local CPU inference.
"""

from prismclean.frameguard.contract import (
    CANONICAL_FPS,
    CANONICAL_HOP_SEC,
    DEFECT_HEAD_INDICES,
    DEFECT_NAMES,
    FRAMEGUARD_SCHEMA_VERSION,
    PHYSICS_SR,
    TARGET_NAMES,
    VOCAL_ACTIVITY_INDEX,
    WAVLM_CONV_RF,
    WAVLM_CONV_STRIDE,
    WAVLM_LEFT_PAD,
    WAVLM_SR,
    canonical_num_frames,
    frame_index_to_sample_span,
    frames_to_sample_bounds,
    physics_padding_for_frames,
    sample_span_to_frame_slice,
    select_robust_mono_channel,
    wavlm_padding_for_frames,
)
from prismclean.frameguard.features import (
    PHYSICS_FEATURE_DIM,
    PHYSICS_FEATURE_NAMES,
    extract_physics_features,
    linear_resample_stereo,
)
from prismclean.frameguard.boundaries import (
    BoundaryDecodeResult,
    RiskCalibrationResult,
    calibrate_risk_controlled_thresholds,
    decode_vocal_boundaries,
)

__all__ = [
    "CANONICAL_FPS",
    "CANONICAL_HOP_SEC",
    "DEFECT_HEAD_INDICES",
    "DEFECT_NAMES",
    "FRAMEGUARD_SCHEMA_VERSION",
    "PHYSICS_FEATURE_DIM",
    "PHYSICS_FEATURE_NAMES",
    "PHYSICS_SR",
    "TARGET_NAMES",
    "VOCAL_ACTIVITY_INDEX",
    "WAVLM_CONV_RF",
    "WAVLM_CONV_STRIDE",
    "WAVLM_LEFT_PAD",
    "WAVLM_SR",
    "BoundaryDecodeResult",
    "RiskCalibrationResult",
    "calibrate_risk_controlled_thresholds",
    "canonical_num_frames",
    "decode_vocal_boundaries",
    "extract_physics_features",
    "frame_index_to_sample_span",
    "frames_to_sample_bounds",
    "linear_resample_stereo",
    "physics_padding_for_frames",
    "sample_span_to_frame_slice",
    "select_robust_mono_channel",
    "wavlm_padding_for_frames",
]
