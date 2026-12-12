"""Unit tests for deterministic anchor-shifted high-precision multi-shard reduction."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from guqin_silk_rank.overtone_fold import (
    OvertoneFoldError,
    OvertoneFolderService,
    merge_feature_moments,
    merge_shard_packets,
    reduce_shifted_series,
)
from guqin_silk_rank.paulownia_in import PaulowniaIngestService
from guqin_silk_rank.pipeline import build_synthetic_workshop_candidates
from guqin_silk_rank.tension_norm import FEATURE_NAMES, TensionFeatureScaler
from guqin_silk_rank.warp_shield import SoundboardWarpShield


def _build_shielded(n_inst: int = 8, craft_version: str = "tang_v2026_04"):
    raw = build_synthetic_workshop_candidates(n_inst, craft_version=craft_version, seed=42, include_edge_cases=True)
    ingest = PaulowniaIngestService()
    scaler = TensionFeatureScaler()
    shield = SoundboardWarpShield()
    ing = ingest.ingest(raw, expected_craft_version=craft_version)
    prof = scaler.fit(ing.active_records, craft_version)
    vecs = scaler.transform(ing.active_records, prof)
    return shield.adjudicate(vecs).items


class TestOvertoneFold(unittest.TestCase):
    def test_large_offset_1e9_plus_delta_resists_catastrophic_cancellation(self) -> None:
        base = Decimal("1000000000")
        deltas = [Decimal("0.001") * Decimal(i) for i in range(1, 11)]
        shifted_series = [(base + d, Decimal("1")) for d in deltas]
        zero_based = [(d, Decimal("1")) for d in deltas]

        m_shifted = reduce_shifted_series("tension", shifted_series)
        m_zero = reduce_shifted_series("tension", zero_based)

        self.assertLessEqual(abs(m_shifted.variance() - m_zero.variance()), Decimal("1e-35"))
        self.assertEqual(m_shifted.mean - base, m_zero.mean)

    def test_merge_feature_moments_is_associative_and_commutative(self) -> None:
        base = Decimal("1000000000")
        s1 = [(base + Decimal("0.11"), Decimal("1")), (base + Decimal("0.29"), Decimal("0.25"))]
        s2 = [(base + Decimal("0.43"), Decimal("1")), (base + Decimal("0.71"), Decimal("1"))]
        s3 = [(base + Decimal("0.97"), Decimal("0.25")), (base + Decimal("1.13"), Decimal("1"))]

        m1 = reduce_shifted_series("q", s1)
        m2 = reduce_shifted_series("q", s2)
        m3 = reduce_shifted_series("q", s3)

        left_assoc = merge_feature_moments(merge_feature_moments(m1, m2), m3)
        right_assoc = merge_feature_moments(m1, merge_feature_moments(m2, m3))
        swapped = merge_feature_moments(merge_feature_moments(m3, m1), m2)
        direct = reduce_shifted_series("q", s1 + s2 + s3)

        for candidate in (left_assoc, right_assoc, swapped):
            self.assertLessEqual(abs(candidate.mean - direct.mean), Decimal("1e-35"))
            self.assertLessEqual(abs(candidate.variance() - direct.variance()), Decimal("1e-35"))

    def test_five_topology_folding_produces_identical_digest_and_moments(self) -> None:
        items = list(_build_shielded(10))
        shuffled = list(items)
        random.Random(99).shuffle(shuffled)
        folder = OvertoneFolderService()

        s_single = folder.fold_micro_batches(items, batch_size=1)
        s_micro = folder.fold_micro_batches(items, batch_size=5)
        s_full = folder.fold_micro_batches(items, batch_size=len(items))
        s_shuf = folder.fold_micro_batches(shuffled, batch_size=3)
        s_bench = folder.fold_by_bench(shuffled)

        digests = {s_single.digest_sha256, s_micro.digest_sha256, s_full.digest_sha256, s_shuf.digest_sha256, s_bench.digest_sha256}
        self.assertEqual(len(digests), 1)
        for name in FEATURE_NAMES:
            ref_var = s_full.feature_moments[name].variance()
            for other in (s_single, s_micro, s_shuf, s_bench):
                self.assertLessEqual(abs(other.feature_moments[name].variance() - ref_var), Decimal("1e-30"))

    def test_quarantined_zero_weight_items_do_not_affect_folded_moments(self) -> None:
        items = list(_build_shielded(6))
        non_quarantined = [item for item in items if not item.quarantined]
        self.assertLess(len(non_quarantined), len(items))

        folder = OvertoneFolderService()
        with_q = folder.fold_micro_batches(items, batch_size=4)
        without_q = folder.fold_micro_batches(non_quarantined, batch_size=4)
        self.assertEqual(with_q.digest_sha256, without_q.digest_sha256)
        self.assertEqual(with_q.active_items, without_q.active_items)

    def test_rejects_cross_craft_shard_merge_and_duplicate_keys(self) -> None:
        items_a = _build_shielded(3, craft_version="tang_v2026_04")
        items_b = _build_shielded(3, craft_version="song_v2026_05")
        folder = OvertoneFolderService()
        pkt_a = folder.fold_shard("a", items_a)
        pkt_b = folder.fold_shard("b", items_b)
        with self.assertRaises(OvertoneFoldError):
            merge_shard_packets([pkt_a, pkt_b])
        with self.assertRaises(OvertoneFoldError):
            merge_shard_packets([pkt_a, pkt_a])

    def test_rejects_empty_merge_and_invalid_batch_size(self) -> None:
        folder = OvertoneFolderService()
        with self.assertRaises(OvertoneFoldError):
            merge_shard_packets([])
        with self.assertRaises(OvertoneFoldError):
            folder.fold_micro_batches((), batch_size=0)


if __name__ == "__main__":
    unittest.main()
