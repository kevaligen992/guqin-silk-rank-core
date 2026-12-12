"""Micro-batch gradient accumulation, craft-version reset isolation, and deterministic ranking."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from guqin_silk_rank.overtone_fold.contracts import FoldedAcousticState
from guqin_silk_rank.tension_norm.contracts import FEATURE_NAMES
from guqin_silk_rank.warp_shield.contracts import ShieldedCandidate

from .contracts import (
    CraftVersionConflictError,
    GradientAccumulationSnapshot,
    RankStepReport,
    RankedSilkCandidate,
    RankerHyperParams,
    RankerWeights,
)

_RANK_PREC = 50
_SCORE_QUANT = Decimal("1e-18")
_WEIGHT_QUANT = Decimal("1e-24")


class SilkRankAccumulator:
    """High-precision micro-batch gradient accumulator locked to one craft version."""

    def __init__(self, craft_version: str) -> None:
        self._craft_version = craft_version
        self._dim = len(FEATURE_NAMES)
        self._grad_w_num: list[Decimal] = [Decimal("0")] * self._dim
        self._grad_b_num = Decimal("0")
        self._total_weight = Decimal("0")
        self._micro_batches = 0
        self._active_samples = 0

    @property
    def craft_version(self) -> str:
        return self._craft_version

    def snapshot(self) -> GradientAccumulationSnapshot:
        """Return immutable view of currently accumulated gradient numerators."""
        return GradientAccumulationSnapshot(
            self._craft_version,
            self._micro_batches,
            self._active_samples,
            self._total_weight,
            tuple(self._grad_w_num),
            self._grad_b_num,
        )

    def reset_for_version(self, new_craft_version: str) -> int:
        """Zero out all accumulated gradient buffers and lock to a new craft version."""
        discarded = self._micro_batches
        self._craft_version = new_craft_version
        self._grad_w_num = [Decimal("0")] * self._dim
        self._grad_b_num = Decimal("0")
        self._total_weight = Decimal("0")
        self._micro_batches = 0
        self._active_samples = 0
        return discarded

    def clear(self) -> None:
        """Reset accumulation buffers while keeping the locked craft version."""
        self.reset_for_version(self._craft_version)

    def accumulate(self, items: Sequence[ShieldedCandidate], weights: RankerWeights) -> GradientAccumulationSnapshot:
        """Accumulate weighted squared-error ranking gradients in 50-digit Decimal."""
        if weights.craft_version != self._craft_version:
            raise CraftVersionConflictError(f"Weight craft '{weights.craft_version}' != lock '{self._craft_version}'")
        with localcontext() as ctx:
            ctx.prec = _RANK_PREC
            for item in sorted(items, key=lambda x: x.vector.canonical_key):
                vec = item.vector
                if vec.craft_version != self._craft_version:
                    raise CraftVersionConflictError(
                        f"Candidate craft '{vec.craft_version}' != lock '{self._craft_version}'; call reset_for_version first"
                    )
                if item.quarantined or item.sample_weight <= Decimal("0"):
                    continue
                pred = weights.bias
                for i in range(self._dim):
                    if vec.valid_mask[i]:
                        pred += weights.weights[i] * vec.features[i]
                w_err = item.sample_weight * (pred - Decimal(repr(vec.target_relevance)))
                self._grad_b_num += w_err
                for i in range(self._dim):
                    if vec.valid_mask[i]:
                        self._grad_w_num[i] += w_err * vec.features[i]
                self._total_weight += item.sample_weight
                self._active_samples += 1
        self._micro_batches += 1
        return self.snapshot()


class TimbreRankerService:
    """Craft-locked silk-string timbre ranker supporting exact micro-batch stepping."""

    def __init__(self, craft_version: str, hyperparams: RankerHyperParams | None = None) -> None:
        self._hyperparams = hyperparams or RankerHyperParams()
        self._accumulator = SilkRankAccumulator(craft_version)

    @property
    def craft_version(self) -> str:
        return self._accumulator.craft_version

    @property
    def hyperparams(self) -> RankerHyperParams:
        return self._hyperparams

    def accumulator_snapshot(self) -> GradientAccumulationSnapshot:
        return self._accumulator.snapshot()

    def switch_craft_version(self, new_craft_version: str) -> int:
        """Switch craft version with mandatory zero-flush of stale gradient state."""
        return self._accumulator.reset_for_version(new_craft_version)

    def accumulate_micro_batch(self, items: Sequence[ShieldedCandidate], weights: RankerWeights) -> GradientAccumulationSnapshot:
        """Add one micro-batch of shielded candidates to the locked gradient buffer."""
        return self._accumulator.accumulate(items, weights)

    def apply_accumulated_step(
        self,
        weights: RankerWeights,
        folded_state: FoldedAcousticState | None = None,
    ) -> RankStepReport:
        """Normalize accumulated gradients, apply L2 regularization & clipping, and step weights."""
        if weights.craft_version != self._accumulator.craft_version:
            raise CraftVersionConflictError(f"Weight craft '{weights.craft_version}' != '{self._accumulator.craft_version}'")
        if folded_state is not None and folded_state.craft_version != weights.craft_version:
            raise CraftVersionConflictError(f"Folded state craft '{folded_state.craft_version}' != '{weights.craft_version}'")

        snap = self._accumulator.snapshot()
        hp = self._hyperparams
        if snap.accumulated_weight <= Decimal("0"):
            self._accumulator.clear()
            return RankStepReport(weights.craft_version, weights, weights, snap.micro_batches_seen, 0, Decimal("0"), Decimal("0"), Decimal("0"), False)

        with localcontext() as ctx:
            ctx.prec = _RANK_PREC
            inv_w = Decimal("1") / snap.accumulated_weight
            grad_w: list[Decimal] = []
            for idx, name in enumerate(FEATURE_NAMES):
                reg = hp.l2_reg
                if folded_state is not None:
                    reg = hp.l2_reg * (Decimal("1") + folded_state.feature_moments[name].variance() * Decimal("0.01"))
                grad_w.append(snap.grad_w_numerators[idx] * inv_w + reg * weights.weights[idx])
            grad_b = snap.grad_b_numerator * inv_w

            sq_norm = grad_b * grad_b + sum((g * g for g in grad_w), Decimal("0"))
            raw_norm = sq_norm.sqrt() if sq_norm > Decimal("0") else Decimal("0")
            clipped = raw_norm > hp.grad_clip_norm
            if clipped:
                ratio = hp.grad_clip_norm / raw_norm
                grad_w = [g * ratio for g in grad_w]
                grad_b *= ratio
                applied_norm = hp.grad_clip_norm
            else:
                applied_norm = raw_norm

            new_w = tuple((w - hp.learning_rate * g).quantize(_WEIGHT_QUANT) for w, g in zip(weights.weights, grad_w))
            new_b = (weights.bias - hp.learning_rate * hp.bias_lr_scale * grad_b).quantize(_WEIGHT_QUANT)

        updated = RankerWeights(
            weights.craft_version, weights.revision + 1, new_w, new_b,
            snap.accumulated_weight, applied_norm.quantize(_SCORE_QUANT), clipped,
        )
        self._accumulator.clear()
        return RankStepReport(
            weights.craft_version, weights, updated, snap.micro_batches_seen, snap.active_samples_seen,
            snap.accumulated_weight, raw_norm.quantize(_SCORE_QUANT), applied_norm.quantize(_SCORE_QUANT), clipped,
        )

    def score_candidate(self, item: ShieldedCandidate, weights: RankerWeights) -> Decimal:
        """Compute deterministic quantized score for a single shielded candidate."""
        vec = item.vector
        if vec.craft_version != weights.craft_version:
            raise CraftVersionConflictError(f"Candidate craft '{vec.craft_version}' != '{weights.craft_version}'")
        with localcontext() as ctx:
            ctx.prec = _RANK_PREC
            sc = weights.bias + sum(
                (weights.weights[i] * vec.features[i] for i in range(len(FEATURE_NAMES)) if vec.valid_mask[i]),
                Decimal("0"),
            )
            if item.heritage_preserved:
                sc += Decimal("0.05")
            if item.quarantined:
                sc -= Decimal("1000")
            return sc.quantize(_SCORE_QUANT)

    def score_and_rank(self, items: Iterable[ShieldedCandidate], weights: RankerWeights) -> tuple[RankedSilkCandidate, ...]:
        """Score and deterministically rank candidates per (instrument_id, string_slot)."""
        grouped: dict[tuple[str, int], list[tuple[Decimal, ShieldedCandidate]]] = {}
        for item in items:
            grouped.setdefault((item.vector.instrument_id, item.vector.string_slot), []).append((self.score_candidate(item, weights), item))
        ranked: list[RankedSilkCandidate] = []
        for gkey in sorted(grouped):
            entries = sorted(
                grouped[gkey],
                key=lambda p: (-p[0], p[1].vector.candidate_gauge_id, p[1].vector.bench_id, p[1].vector.lacquer_epoch_ms),
            )
            for pos, (sc, it) in enumerate(entries, start=1):
                v = it.vector
                ranked.append(
                    RankedSilkCandidate(v.instrument_id, v.string_slot, v.candidate_gauge_id, v.bench_id, v.lacquer_epoch_ms, sc, pos, it.heritage_preserved, it.quarantined, it.sample_weight)
                )
        return tuple(ranked)
