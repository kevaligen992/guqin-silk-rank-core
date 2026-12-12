"""Versioned acoustic and silk-tension feature scaling with sentinel isolation."""

from .contracts import (
    DEFAULT_SENTINELS,
    FEATURE_NAMES,
    FeatureColumnStat,
    NormalizedSilkVector,
    ScalerCraftProfile,
    TensionScaleError,
)
from .service import (
    TensionFeatureScaler,
    extract_raw_feature_map,
    is_missing_sentinel,
    stabilize_extreme_scalar,
)

__all__ = [
    "DEFAULT_SENTINELS",
    "FEATURE_NAMES",
    "FeatureColumnStat",
    "NormalizedSilkVector",
    "ScalerCraftProfile",
    "TensionFeatureScaler",
    "TensionScaleError",
    "extract_raw_feature_map",
    "is_missing_sentinel",
    "stabilize_extreme_scalar",
]
