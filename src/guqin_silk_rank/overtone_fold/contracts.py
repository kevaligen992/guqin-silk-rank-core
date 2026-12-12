"""Data contracts for high-precision anchor-shifted multi-shard acoustic reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext

_QUANT_PREC = 50
_DISPLAY_QUANT = Decimal("1e-18")


class OvertoneFoldError(ValueError):
    """Raised when merging incompatible craft shards or invalid weight states."""


@dataclass(frozen=True)
class FeatureMomentState:
    """Exact weighted first and second central moment state in 50-digit Decimal."""

    feature_name: str
    count: int
    total_weight: Decimal
    mean: Decimal
    sum_sq_dev: Decimal

    def variance(self) -> Decimal:
        """Return weighted population variance (0 when total_weight is 0)."""
        if self.total_weight <= Decimal("0") or self.count == 0:
            return Decimal("0")
        with localcontext() as ctx:
            ctx.prec = _QUANT_PREC
            var = self.sum_sq_dev / self.total_weight
            return var if var > Decimal("0") else Decimal("0")

    def quantized_mean(self) -> Decimal:
        """Return stably quantized mean for cross-mode comparison and digesting."""
        return self.mean.quantize(_DISPLAY_QUANT)

    def quantized_variance(self) -> Decimal:
        """Return stably quantized variance for cross-mode comparison and digesting."""
        return self.variance().quantize(_DISPLAY_QUANT)


@dataclass(frozen=True)
class ShardMomentPacket:
    """Reducible shard summary from one workshop bench or micro-batch slice."""

    shard_id: str
    craft_version: str
    active_items: int
    total_weight: Decimal
    feature_moments: dict[str, FeatureMomentState]
    target_moment: FeatureMomentState
    canonical_keys: tuple[tuple[str, int, str, str, int], ...]


@dataclass(frozen=True)
class FoldedAcousticState:
    """Unified reduced acoustic state across merged shards or micro-batches."""

    craft_version: str
    shard_ids: tuple[str, ...]
    active_items: int
    total_weight: Decimal
    feature_moments: dict[str, FeatureMomentState]
    target_moment: FeatureMomentState
    digest_sha256: str

    def mean_vector(self, feature_names: tuple[str, ...]) -> tuple[Decimal, ...]:
        """Return ordered tuple of feature means matching feature_names."""
        return tuple(self.feature_moments[name].mean for name in feature_names)

    def variance_vector(self, feature_names: tuple[str, ...]) -> tuple[Decimal, ...]:
        """Return ordered tuple of feature variances matching feature_names."""
        return tuple(self.feature_moments[name].variance() for name in feature_names)
