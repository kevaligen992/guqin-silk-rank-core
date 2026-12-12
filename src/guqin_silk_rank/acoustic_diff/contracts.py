"""Data contracts for ranking consistency reconciliation and O(N) scaling telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RankingDiffReport:
    """Comparison summary between reference and candidate silk-string rankings."""

    exact_rank_match: bool
    groups_compared: int
    candidates_compared: int
    top1_agreement_rate: float
    kendall_agreement_rate: float
    max_abs_score_residual: Decimal
    rank_mismatches: tuple[str, ...]
    tolerance: Decimal
    same_gauge_bench_swaps: tuple[str, ...] = ()
    baseline_digest: str = ""
    baseline_revision: int = 0
    usable_for_version_change: bool = True

    @property
    def passed(self) -> bool:
        return self.exact_rank_match and self.max_abs_score_residual <= self.tolerance


@dataclass(frozen=True)
class ReconciliationAdjudication:
    """Verdict on whether a recorded reconciliation still authorizes a craft version change."""

    batch_id: str
    craft_version: str
    usable_for_version_change: bool
    reconciliation_passed: bool
    baseline_digest: str
    baseline_revision: int
    current_baseline_digest: str
    current_baseline_revision: int
    reason: str


@dataclass(frozen=True)
class ModeOutcome:
    """Captured execution state for one topology in the five-state parity harness."""

    mode_name: str
    fold_digest: str
    weights_revision: int
    max_weight_residual: Decimal
    max_score_residual: Decimal
    exact_rank_match: bool
    top1_agreement_rate: float


@dataclass(frozen=True)
class FiveStateParityReport:
    """Verification report across single, micro-batch, full, shuffled, and sharded modes."""

    all_passed: bool
    reference_digest: str
    modes: tuple[ModeOutcome, ...]
    max_weight_residual_overall: Decimal
    max_score_residual_overall: Decimal


@dataclass(frozen=True)
class ScalingProbePoint:
    """Measured throughput, P95 latency, and tracemalloc peak memory at one scale."""

    instruments: int
    candidates: int
    batch_size: int
    elapsed_ms: float
    throughput_cps: float
    p95_ms: float
    peak_kb: float


@dataclass(frozen=True)
class ScalingBenchmarkReport:
    """O(N) scaling verification report across increasing workshop workloads."""

    points: tuple[ScalingProbePoint, ...]
    linear_scaling_ratio: float
    within_linear_envelope: bool
