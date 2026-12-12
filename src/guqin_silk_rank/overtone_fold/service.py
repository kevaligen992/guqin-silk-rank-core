"""Canonical-sorted, anchor-shifted Decimal(prec=50) reduction across shards and micro-batches."""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from guqin_silk_rank.tension_norm.contracts import FEATURE_NAMES
from guqin_silk_rank.warp_shield.contracts import ShieldedCandidate

from .contracts import (
    FeatureMomentState,
    FoldedAcousticState,
    OvertoneFoldError,
    ShardMomentPacket,
)

_FOLD_PREC = 50
_DIGEST_QUANT = Decimal("1e-24")


def reduce_shifted_series(
    feature_name: str,
    observations: Sequence[tuple[Decimal, Decimal]],
) -> FeatureMomentState:
    """Compute exact weighted mean and central second moment using first-value anchor shifting."""
    valid = [(v, w) for v, w in observations if w > Decimal("0")]
    if not valid:
        return FeatureMomentState(feature_name, 0, Decimal("0"), Decimal("0"), Decimal("0"))
    with localcontext() as ctx:
        ctx.prec = _FOLD_PREC
        anchor = valid[0][0]
        total_w = sum_wd = sum_wd2 = Decimal("0")
        for val, weight in valid:
            delta = val - anchor
            total_w += weight
            sum_wd += weight * delta
            sum_wd2 += weight * delta * delta
        mean = anchor + sum_wd / total_w
        m2 = sum_wd2 - (sum_wd * sum_wd) / total_w
        return FeatureMomentState(feature_name, len(valid), total_w, mean, max(Decimal("0"), m2))


def merge_feature_moments(left: FeatureMomentState, right: FeatureMomentState) -> FeatureMomentState:
    """Associatively and commutatively combine two weighted central moment states."""
    if left.feature_name != right.feature_name:
        raise OvertoneFoldError(f"Mismatched features: '{left.feature_name}' vs '{right.feature_name}'")
    if left.count == 0 or left.total_weight <= Decimal("0"):
        return right
    if right.count == 0 or right.total_weight <= Decimal("0"):
        return left
    with localcontext() as ctx:
        ctx.prec = _FOLD_PREC
        w_a, w_b = left.total_weight, right.total_weight
        w_tot = w_a + w_b
        delta = right.mean - left.mean
        mean = left.mean + delta * (w_b / w_tot)
        m2 = left.sum_sq_dev + right.sum_sq_dev + (delta * delta) * (w_a * w_b / w_tot)
        return FeatureMomentState(left.feature_name, left.count + right.count, w_tot, mean, max(Decimal("0"), m2))


def _state_digest(
    craft_version: str,
    active_items: int,
    total_weight: Decimal,
    features: dict[str, FeatureMomentState],
    target: FeatureMomentState,
) -> str:
    h = hashlib.sha256()
    h.update(f"ver={craft_version}|n={active_items}|w={total_weight.quantize(_DIGEST_QUANT)}".encode())
    for name in sorted(features):
        st = features[name]
        h.update(f"|{name}:{st.count}:{st.total_weight.quantize(_DIGEST_QUANT)}:{st.mean.quantize(_DIGEST_QUANT)}:{st.variance().quantize(_DIGEST_QUANT)}".encode())
    h.update(f"|target:{target.count}:{target.total_weight.quantize(_DIGEST_QUANT)}:{target.mean.quantize(_DIGEST_QUANT)}:{target.variance().quantize(_DIGEST_QUANT)}".encode())
    return h.hexdigest()


def merge_shard_packets(packets: Sequence[ShardMomentPacket]) -> FoldedAcousticState:
    """Deterministically merge an arbitrary sequence of workshop shard packets."""
    if not packets:
        raise OvertoneFoldError("Cannot merge an empty sequence of shard packets")
    versions = {p.craft_version for p in packets}
    if len(versions) > 1:
        raise OvertoneFoldError(f"Cannot merge shards across craft versions: {sorted(versions)}")
    craft_version = next(iter(versions))
    ordered = sorted(packets, key=lambda p: (p.shard_id, p.canonical_keys))

    seen: set[tuple[str, int, str, str, int]] = set()
    for pkt in ordered:
        for key in pkt.canonical_keys:
            if key in seen:
                raise OvertoneFoldError(f"Duplicate canonical candidate key across shards: {key}")
            seen.add(key)

    merged = {n: FeatureMomentState(n, 0, Decimal("0"), Decimal("0"), Decimal("0")) for n in FEATURE_NAMES}
    m_target = FeatureMomentState("target_relevance", 0, Decimal("0"), Decimal("0"), Decimal("0"))
    tot_n = 0
    tot_w = Decimal("0")
    with localcontext() as ctx:
        ctx.prec = _FOLD_PREC
        for pkt in ordered:
            tot_n += pkt.active_items
            tot_w += pkt.total_weight
            for name in FEATURE_NAMES:
                merged[name] = merge_feature_moments(merged[name], pkt.feature_moments[name])
            m_target = merge_feature_moments(m_target, pkt.target_moment)
    digest = _state_digest(craft_version, tot_n, tot_w, merged, m_target)
    return FoldedAcousticState(craft_version, tuple(p.shard_id for p in ordered), tot_n, tot_w, merged, m_target, digest)


class OvertoneFolderService:
    """Build and fold deterministic workshop shard packets from shielded candidates."""

    def fold_shard(
        self,
        shard_id: str,
        items: Iterable[ShieldedCandidate],
        craft_version: str | None = None,
    ) -> ShardMomentPacket:
        """Reduce one shard or micro-batch of shielded candidates using canonical key order."""
        ordered = sorted(items, key=lambda item: item.vector.canonical_key)
        active = [it for it in ordered if not it.quarantined and it.sample_weight > Decimal("0")]
        ver = craft_version if craft_version is not None else (ordered[0].vector.craft_version if ordered else "unassigned")
        for it in ordered:
            if it.vector.craft_version != ver:
                raise OvertoneFoldError(f"Shard '{shard_id}' mixes craft '{it.vector.craft_version}' with '{ver}'")

        f_states = {
            name: reduce_shifted_series(name, [(it.vector.features[i], it.sample_weight) for it in active if it.vector.valid_mask[i]])
            for i, name in enumerate(FEATURE_NAMES)
        }
        t_state = reduce_shifted_series("target_relevance", [(Decimal(repr(it.vector.target_relevance)), it.sample_weight) for it in active])
        with localcontext() as ctx:
            ctx.prec = _FOLD_PREC
            tot_w = sum((it.sample_weight for it in active), Decimal("0"))
        return ShardMomentPacket(shard_id, ver, len(active), tot_w, f_states, t_state, tuple(it.vector.canonical_key for it in active))

    def fold_micro_batches(
        self,
        items: Sequence[ShieldedCandidate],
        batch_size: int,
        craft_version: str | None = None,
    ) -> FoldedAcousticState:
        """Fold shielded items by micro-batch chunks and merge associatively."""
        if batch_size <= 0:
            raise OvertoneFoldError("batch_size must be a positive integer")
        ordered = sorted(items, key=lambda item: item.vector.canonical_key)
        if not ordered:
            return merge_shard_packets([self.fold_shard("empty", (), craft_version=craft_version)])
        packets = [
            self.fold_shard(f"mb_{i // batch_size:04d}", ordered[i : i + batch_size], craft_version)
            for i in range(0, len(ordered), batch_size)
        ]
        return merge_shard_packets(packets)

    def fold_by_bench(
        self,
        items: Sequence[ShieldedCandidate],
        craft_version: str | None = None,
    ) -> FoldedAcousticState:
        """Partition items by workshop bench_id, fold each shard independently, and merge."""
        grouped: dict[str, list[ShieldedCandidate]] = {}
        for item in items:
            grouped.setdefault(item.vector.bench_id, []).append(item)
        if not grouped:
            return merge_shard_packets([self.fold_shard("empty", (), craft_version=craft_version)])
        packets = [self.fold_shard(f"bench_{bid}", grp, craft_version) for bid, grp in sorted(grouped.items())]
        return merge_shard_packets(packets)
