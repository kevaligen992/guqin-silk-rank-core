"""Deterministic multi-workshop shard reduction with shifted high-precision moments."""

from .contracts import (
    FeatureMomentState,
    FoldedAcousticState,
    OvertoneFoldError,
    ShardMomentPacket,
)
from .service import (
    OvertoneFolderService,
    merge_feature_moments,
    merge_shard_packets,
    reduce_shifted_series,
)

__all__ = [
    "FeatureMomentState",
    "FoldedAcousticState",
    "OvertoneFoldError",
    "OvertoneFolderService",
    "ShardMomentPacket",
    "merge_feature_moments",
    "merge_shard_packets",
    "reduce_shifted_series",
]
