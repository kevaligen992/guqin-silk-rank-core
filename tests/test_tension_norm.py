"""Unit tests for versioned tension feature scaling, sentinels, and extreme magnitudes."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from guqin_silk_rank.paulownia_in import PaulowniaIngestService, SoundboardCandidate
from guqin_silk_rank.tension_norm import (
    FEATURE_NAMES,
    TensionFeatureScaler,
    TensionScaleError,
    is_missing_sentinel,
    stabilize_extreme_scalar,
)


def _make_cand(
    inst_id: str,
    thickness: float | None = 12.0,
    camber: float | None = 8.0,
    strands: float | None = 108.0,
    twist: float | None = 145.0,
    tension: float | None = 36.0,
    humidity: float | None = 50.0,
    q_factor: float | None = 90.0,
    sustain: float | None = 5.5,
    craft_version: str = "tang_v2026_04",
) -> SoundboardCandidate:
    return SoundboardCandidate(
        instrument_id=inst_id,
        bench_id="suzhou_east",
        craft_version=craft_version,
        string_slot=1,
        candidate_gauge_id="tai_gu_1",
        lacquer_epoch_ms=1000,
        panel_thickness_mm=thickness,
        arch_camber_mm=camber,
        cavity_volume_cc=2600.0,
        silk_strands=strands,
        twist_turns_per_m=twist,
        silk_tension_n=tension,
        humidity_rh_pct=humidity,
        overtone_q_factor=q_factor,
        sustain_sec=sustain,
        target_relevance=0.75,
    )


class TestTensionNorm(unittest.TestCase):
    def test_sentinel_values_are_isolated_from_fit_and_transform(self) -> None:
        ingest = PaulowniaIngestService()
        scaler = TensionFeatureScaler()
        clean = [
            _make_cand("qin_1", tension=34.0),
            _make_cand("qin_2", tension=38.0),
        ]
        with_sentinels = clean + [
            _make_cand("qin_3", tension=-999.0, humidity=float("nan")),
            _make_cand("qin_4", tension=-9999.0, sustain=None),
            _make_cand("qin_5", tension=float("inf"), q_factor=-999.0),
        ]
        b_clean = ingest.ingest(clean)
        b_dirty = ingest.ingest(with_sentinels)
        p_clean = scaler.fit(b_clean.active_records, "tang_v2026_04")
        p_dirty = scaler.fit(b_dirty.active_records, "tang_v2026_04")

        self.assertEqual(p_clean.stats["silk_tension_n"].mean, p_dirty.stats["silk_tension_n"].mean)
        self.assertEqual(p_clean.stats["silk_tension_n"].std, p_dirty.stats["silk_tension_n"].std)

        vecs = scaler.transform(b_dirty.active_records, p_dirty)
        by_id = {v.instrument_id: v for v in vecs}
        t_idx = FEATURE_NAMES.index("silk_tension_n")
        self.assertFalse(by_id["qin_3"].valid_mask[t_idx])
        self.assertEqual(by_id["qin_3"].features[t_idx], Decimal("0"))
        self.assertEqual(by_id["qin_3"].sentinel_count, 2)

    def test_extreme_magnitudes_1e120_and_1e_neg120_map_without_overflow_or_collapse(self) -> None:
        hi_val, hi_flag = stabilize_extreme_scalar(1e120)
        lo_val, lo_flag = stabilize_extreme_scalar(1e-120)
        neg_lo_val, neg_lo_flag = stabilize_extreme_scalar(-1e-120)

        self.assertTrue(hi_flag and lo_flag and neg_lo_flag)
        self.assertTrue(math.isfinite(float(hi_val)))
        self.assertGreater(hi_val, Decimal("100"))
        self.assertGreater(lo_val, Decimal("0"))
        self.assertLess(neg_lo_val, Decimal("0"))
        self.assertEqual(lo_val, neg_lo_val.copy_negate())

    def test_extreme_scale_batch_transform_produces_finite_vectors(self) -> None:
        ingest = PaulowniaIngestService()
        scaler = TensionFeatureScaler()
        records = [
            _make_cand("qin_hi", tension=1e120, sustain=1e-120),
            _make_cand("qin_mid", tension=36.0, sustain=5.5),
            _make_cand("qin_lo", tension=1e-120, sustain=1e120),
        ]
        batch = ingest.ingest(records)
        profile = scaler.fit(batch.active_records, "tang_v2026_04")
        vecs = scaler.transform(batch.active_records, profile)
        for vec in vecs:
            for val in vec.feature_as_floats():
                self.assertTrue(math.isfinite(val))
        self.assertGreaterEqual(profile.stats["silk_tension_n"].extreme_compressed_count, 2)

    def test_zero_variance_feature_is_protected_against_division_by_zero(self) -> None:
        ingest = PaulowniaIngestService()
        scaler = TensionFeatureScaler()
        records = [
            _make_cand("qin_1", thickness=12.0, tension=35.0),
            _make_cand("qin_2", thickness=12.0, tension=39.0),
            _make_cand("qin_3", thickness=12.0, tension=41.0),
        ]
        batch = ingest.ingest(records)
        profile = scaler.fit(batch.active_records, "tang_v2026_04")
        self.assertIn("panel_thickness_mm", profile.zero_variance_columns())
        vecs = scaler.transform(batch.active_records, profile)
        th_idx = FEATURE_NAMES.index("panel_thickness_mm")
        for vec in vecs:
            self.assertEqual(vec.features[th_idx], Decimal("0"))

    def test_fit_and_transform_reject_mismatched_craft_version(self) -> None:
        ingest = PaulowniaIngestService()
        scaler = TensionFeatureScaler()
        b_tang = ingest.ingest([_make_cand("qin_1", craft_version="tang_v2026_04")])
        b_song = ingest.ingest([_make_cand("qin_2", craft_version="song_v2026_05")])
        profile = scaler.fit(b_tang.active_records, "tang_v2026_04")
        with self.assertRaises(TensionScaleError):
            scaler.transform(b_song.active_records, profile)

    def test_sentinel_detector_handles_special_floats(self) -> None:
        self.assertTrue(is_missing_sentinel(None))
        self.assertTrue(is_missing_sentinel(-999.0))
        self.assertTrue(is_missing_sentinel(float("nan")))
        self.assertTrue(is_missing_sentinel(float("-inf")))
        self.assertFalse(is_missing_sentinel(0.0))
        self.assertFalse(is_missing_sentinel(36.4))


if __name__ == "__main__":
    unittest.main()
