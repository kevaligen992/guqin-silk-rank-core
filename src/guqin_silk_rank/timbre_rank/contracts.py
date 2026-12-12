"""Data contracts for craft-version-locked micro-batch ranking and gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from guqin_silk_rank.tension_norm.contracts import FEATURE_NAMES


class CraftVersionConflictError(RuntimeError):
    """Raised when gradients or records from a different craft version collide."""


@dataclass(frozen=True)
class RankerHyperParams:
    """Hyperparameters governing regularized gradient stepping and norm clipping."""

    learning_rate: Decimal = Decimal("0.08")
    l2_reg: Decimal = Decimal("0.005")
    grad_clip_norm: Decimal = Decimal("2.5")
    bias_lr_scale: Decimal = Decimal("0.5")

    def __post_init__(self) -> None:
        if self.learning_rate <= Decimal("0"):
            raise ValueError("learning_rate must be positive")
        if self.l2_reg < Decimal("0"):
            raise ValueError("l2_reg must be non-negative")
        if self.grad_clip_norm <= Decimal("0"):
            raise ValueError("grad_clip_norm must be positive")


@dataclass(frozen=True)
class RankerWeights:
    """Immutable silk-string timbre ranking parameter vector locked to a craft version."""

    craft_version: str
    revision: int
    weights: tuple[Decimal, ...]
    bias: Decimal
    updated_from_weight: Decimal = Decimal("0")
    gradient_norm: Decimal = Decimal("0")
    clipped: bool = False

    @classmethod
    def initial(cls, craft_version: str) -> "RankerWeights":
        """Create deterministic craft-seeded baseline parameters for the 8 acoustic features."""
        seed_weights = (
            Decimal("0.18"),
            Decimal("0.14"),
            Decimal("0.11"),
            Decimal("0.09"),
            Decimal("0.22"),
            Decimal("-0.12"),
            Decimal("0.31"),
            Decimal("0.24"),
        )
        assert len(seed_weights) == len(FEATURE_NAMES)
        return cls(
            craft_version=craft_version,
            revision=0,
            weights=seed_weights,
            bias=Decimal("0.50"),
        )

    def as_float_dict(self) -> dict[str, float]:
        """Serialize weights keyed by feature name as standard floats."""
        return {
            name: round(float(val), 12)
            for name, val in zip(FEATURE_NAMES, self.weights)
        }


@dataclass(frozen=True)
class GradientAccumulationSnapshot:
    """Inspection snapshot of the current unapplied gradient accumulation buffer."""

    craft_version: str
    micro_batches_seen: int
    active_samples_seen: int
    accumulated_weight: Decimal
    grad_w_numerators: tuple[Decimal, ...]
    grad_b_numerator: Decimal


@dataclass(frozen=True)
class RankStepReport:
    """Audit report produced when applying an accumulated gradient update."""

    craft_version: str
    weights_before: RankerWeights
    weights_after: RankerWeights
    micro_batches_folded: int
    active_samples_folded: int
    total_weight: Decimal
    raw_grad_norm: Decimal
    applied_grad_norm: Decimal
    was_clipped: bool


@dataclass(frozen=True)
class RankedSilkCandidate:
    """Scored and deterministically ranked silk-string pairing candidate."""

    instrument_id: str
    string_slot: int
    candidate_gauge_id: str
    bench_id: str
    lacquer_epoch_ms: int
    score: Decimal
    rank: int
    heritage_preserved: bool
    quarantined: bool
    sample_weight: Decimal
