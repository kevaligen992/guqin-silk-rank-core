"""Pre/post-batch ranking reconciliation, five-state parity verification, and benchmarks."""

from .contracts import (
    FiveStateParityReport,
    ModeOutcome,
    RankingDiffReport,
    ReconciliationAdjudication,
    ScalingBenchmarkReport,
    ScalingProbePoint,
)
from .service import AcousticReconciler, compute_percentile_ms

__all__ = [
    "AcousticReconciler",
    "FiveStateParityReport",
    "ModeOutcome",
    "RankingDiffReport",
    "ReconciliationAdjudication",
    "ScalingBenchmarkReport",
    "ScalingProbePoint",
    "compute_percentile_ms",
]
