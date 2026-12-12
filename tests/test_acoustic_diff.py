"""Unit tests for ranking residual reconciliation, five-state parity, and O(N) scaling bench."""

from __future__ import annotations

import unittest
from decimal import Decimal

from guqin_silk_rank.acoustic_diff import AcousticReconciler, compute_percentile_ms
from guqin_silk_rank.paulownia_in import PaulowniaIngestService
from guqin_silk_rank.pipeline import build_synthetic_workshop_candidates
from guqin_silk_rank.tension_norm import TensionFeatureScaler
from guqin_silk_rank.timbre_rank import RankedSilkCandidate, RankerWeights
from guqin_silk_rank.warp_shield import SoundboardWarpShield


def _shielded_fixture(n_inst: int):
    raw = build_synthetic_workshop_candidates(n_inst, "tang_v2026_04", seed=1420, include_edge_cases=True)
    ingest = PaulowniaIngestService()
    scaler = TensionFeatureScaler()
    shield = SoundboardWarpShield()
    ing = ingest.ingest(raw, expected_craft_version="tang_v2026_04")
    prof = scaler.fit(ing.active_records, "tang_v2026_04")
    return shield.adjudicate(scaler.transform(ing.active_records, prof)).items


class TestAcousticDiff(unittest.TestCase):
    def test_five_state_parity_verifier_passes_all_five_topologies(self) -> None:
        items = _shielded_fixture(10)
        reconciler = AcousticReconciler()
        report = reconciler.verify_five_state_parity(
            items=items,
            initial_weights=RankerWeights.initial("tang_v2026_04"),
            micro_batch_size=3,
        )
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.modes), 5)
        self.assertEqual(report.max_weight_residual_overall, Decimal("0"))
        self.assertEqual(report.max_score_residual_overall, Decimal("0"))
        for mode in report.modes:
            self.assertEqual(mode.fold_digest, report.reference_digest)
            self.assertTrue(mode.exact_rank_match)

    def test_reconcile_rankings_detects_rank_flip_and_score_residual(self) -> None:
        ref = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou", 1000, Decimal("0.90"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "zhong_he_1", "suzhou", 1000, Decimal("0.80"), 2, False, False, Decimal("1")),
        ]
        flipped = [
            RankedSilkCandidate("qin_1", 1, "zhong_he_1", "suzhou", 1000, Decimal("0.92"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou", 1000, Decimal("0.85"), 2, False, False, Decimal("1")),
        ]
        reconciler = AcousticReconciler()
        diff = reconciler.reconcile_rankings(ref, flipped, score_tolerance=Decimal("1e-6"))
        self.assertFalse(diff.passed)
        self.assertFalse(diff.exact_rank_match)
        self.assertEqual(diff.top1_agreement_rate, 0.0)
        self.assertEqual(diff.kendall_agreement_rate, 0.0)
        self.assertEqual(diff.max_abs_score_residual, Decimal("0.12"))
        self.assertEqual(len(diff.rank_mismatches), 1)

    def test_reconcile_rankings_accepts_residual_within_tolerance(self) -> None:
        ref = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou", 1000, Decimal("0.90000000000000"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "zhong_he_1", "suzhou", 1000, Decimal("0.80000000000000"), 2, False, False, Decimal("1")),
        ]
        near = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou", 1000, Decimal("0.90000000000005"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "zhong_he_1", "suzhou", 1000, Decimal("0.79999999999996"), 2, False, False, Decimal("1")),
        ]
        diff = AcousticReconciler().reconcile_rankings(ref, near, score_tolerance=Decimal("1e-12"))
        self.assertTrue(diff.passed)
        self.assertEqual(diff.top1_agreement_rate, 1.0)
        self.assertEqual(diff.kendall_agreement_rate, 1.0)

    def test_reconcile_rankings_flags_missing_candidate_keys(self) -> None:
        ref = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou", 1000, Decimal("0.9"), 1, False, False, Decimal("1")),
        ]
        diff = AcousticReconciler().reconcile_rankings(ref, [])
        self.assertFalse(diff.passed)
        self.assertTrue(diff.rank_mismatches[0].startswith("key_set_mismatch"))

    def test_reconcile_rankings_recognizes_same_gauge_bench_swap(self) -> None:
        ref = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou_east", 1000, Decimal("0.90"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "yangzhou_north", 1000, Decimal("0.80"), 2, False, False, Decimal("1")),
        ]
        swapped = [
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "yangzhou_north", 1000, Decimal("0.90"), 1, False, False, Decimal("1")),
            RankedSilkCandidate("qin_1", 1, "tai_gu_1", "suzhou_east", 1000, Decimal("0.80"), 2, False, False, Decimal("1")),
        ]
        diff = AcousticReconciler().reconcile_rankings(ref, swapped)
        self.assertFalse(diff.passed)
        self.assertFalse(diff.exact_rank_match)
        self.assertEqual(diff.same_gauge_bench_swaps, ("qin_1#slot1",))
        self.assertIn("same_gauge_bench_swap", diff.rank_mismatches[0])
        self.assertEqual(diff.top1_agreement_rate, 0.0)

        identical = AcousticReconciler().reconcile_rankings(ref, list(reversed(ref)))
        self.assertTrue(identical.passed)
        self.assertTrue(identical.exact_rank_match)
        self.assertEqual(identical.same_gauge_bench_swaps, ())
        self.assertEqual(identical.top1_agreement_rate, 1.0)

    def test_scaling_benchmark_measures_throughput_p95_and_peak_memory(self) -> None:
        reconciler = AcousticReconciler()
        report = reconciler.run_scaling_benchmark(
            workload_builder=_shielded_fixture,
            instrument_counts=(12, 24),
            craft_version="tang_v2026_04",
            batch_size=8,
        )
        self.assertEqual(len(report.points), 2)
        for pt in report.points:
            self.assertGreater(pt.throughput_cps, 0.0)
            self.assertGreaterEqual(pt.p95_ms, 0.0)
            self.assertGreater(pt.peak_kb, 0.0)

    def test_compute_percentile_ms_handles_empty_and_sorted_samples(self) -> None:
        self.assertEqual(compute_percentile_ms([], 95.0), 0.0)
        samples = [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 100.0]
        self.assertEqual(compute_percentile_ms(samples, 95.0), 100.0)
        self.assertEqual(compute_percentile_ms(samples, 50.0), 5.0)


if __name__ == "__main__":
    unittest.main()
