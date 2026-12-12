"""Unit tests for soundboard crack/spike quarantine and century-cedar long-tail preservation."""

from __future__ import annotations

import unittest
from decimal import Decimal
from pathlib import Path

from guqin_silk_rank.paulownia_in import PaulowniaIngestService, SoundboardCandidate
from guqin_silk_rank.tension_norm import TensionFeatureScaler
from guqin_silk_rank.warp_shield import (
    CavityPhysicalBounds,
    SoundboardWarpShield,
    WarpShieldError,
    load_cavity_bounds,
)


def _prepare_vectors(candidates: list[SoundboardCandidate]):
    ingest = PaulowniaIngestService()
    scaler = TensionFeatureScaler()
    batch = ingest.ingest(candidates, expected_craft_version="tang_v2026_04")
    profile = scaler.fit(batch.active_records, "tang_v2026_04")
    return scaler.transform(batch.active_records, profile)


def _cand(
    inst_id: str,
    overtone_q: float = 95.0,
    sustain: float = 5.6,
    tension: float = 36.0,
    thickness: float = 12.2,
    pickup_accel_g: float = 1.8,
    wood_grade: str = "standard_paulownia",
    wood_age_years: int = 15,
    panel_crack_flag: bool = False,
) -> SoundboardCandidate:
    return SoundboardCandidate(
        instrument_id=inst_id,
        bench_id="suzhou_east",
        craft_version="tang_v2026_04",
        string_slot=1,
        candidate_gauge_id="tai_gu_1",
        lacquer_epoch_ms=1000,
        panel_thickness_mm=thickness,
        arch_camber_mm=8.5,
        cavity_volume_cc=2700.0,
        silk_strands=108.0,
        twist_turns_per_m=142.0,
        silk_tension_n=tension,
        humidity_rh_pct=52.0,
        overtone_q_factor=overtone_q,
        sustain_sec=sustain,
        pickup_accel_g=pickup_accel_g,
        wood_grade=wood_grade,
        wood_age_years=wood_age_years,
        panel_crack_flag=panel_crack_flag,
        target_relevance=0.8,
    )


class TestWarpShield(unittest.TestCase):
    def test_cracked_panel_and_pickup_spike_are_quarantined_to_zero_weight(self) -> None:
        vecs = _prepare_vectors(
            [
                _cand("qin_healthy"),
                _cand("qin_cracked", panel_crack_flag=True),
                _cand("qin_spike", pickup_accel_g=72.0),
            ]
        )
        shield = SoundboardWarpShield()
        res = shield.adjudicate(vecs)
        by_id = {item.vector.instrument_id: item for item in res.items}
        self.assertFalse(by_id["qin_healthy"].quarantined)
        self.assertEqual(by_id["qin_healthy"].sample_weight, Decimal("1"))
        self.assertTrue(by_id["qin_cracked"].quarantined)
        self.assertEqual(by_id["qin_cracked"].sample_weight, Decimal("0"))
        self.assertEqual(by_id["qin_cracked"].reason, "panel_split_crack")
        self.assertTrue(by_id["qin_spike"].quarantined)
        self.assertEqual(by_id["qin_spike"].reason, "pickup_sensor_spike")

    def test_century_cedar_high_resonance_long_tail_is_preserved_at_full_weight(self) -> None:
        vecs = _prepare_vectors(
            [
                _cand("qin_std"),
                _cand(
                    "qin_century",
                    overtone_q=315.0,
                    sustain=14.2,
                    wood_grade="century_cedar",
                    wood_age_years=130,
                ),
            ]
        )
        shield = SoundboardWarpShield()
        res = shield.adjudicate(vecs)
        by_id = {item.vector.instrument_id: item for item in res.items}
        heirloom = by_id["qin_century"]
        self.assertFalse(heirloom.quarantined)
        self.assertTrue(heirloom.heritage_preserved)
        self.assertEqual(heirloom.sample_weight, Decimal("1"))
        self.assertEqual(heirloom.disposition, "heritage_preserved")
        self.assertEqual(res.summary.heritage_preserved_count, 1)

    def test_unverified_standard_wood_high_resonance_is_downweighted(self) -> None:
        vecs = _prepare_vectors(
            [
                _cand("qin_normal", overtone_q=95.0),
                _cand("qin_unverified_tail", overtone_q=260.0, wood_grade="standard_paulownia", wood_age_years=10),
            ]
        )
        shield = SoundboardWarpShield()
        res = shield.adjudicate(vecs)
        by_id = {item.vector.instrument_id: item for item in res.items}
        tail = by_id["qin_unverified_tail"]
        self.assertFalse(tail.quarantined)
        self.assertFalse(tail.heritage_preserved)
        self.assertEqual(tail.disposition, "downweighted_outlier")
        self.assertEqual(tail.sample_weight, Decimal("0.25"))

    def test_physical_bound_violations_quarantine_impossible_tension_and_thickness(self) -> None:
        vecs = _prepare_vectors(
            [
                _cand("qin_ok"),
                _cand("qin_snap_tension", tension=95.0),
                _cand("qin_paper_thin", thickness=2.1),
                _cand("qin_impossible_q", overtone_q=900.0, wood_grade="century_cedar", wood_age_years=150),
            ]
        )
        shield = SoundboardWarpShield()
        res = shield.adjudicate(vecs)
        by_id = {item.vector.instrument_id: item for item in res.items}
        self.assertEqual(by_id["qin_snap_tension"].reason, "silk_tension_out_of_bounds")
        self.assertEqual(by_id["qin_paper_thin"].reason, "panel_thickness_out_of_bounds")
        self.assertEqual(by_id["qin_impossible_q"].reason, "overtone_q_impossible")
        self.assertEqual(res.summary.quarantined_count, 3)

    def test_load_cavity_bounds_from_config_file(self) -> None:
        cfg = Path(__file__).resolve().parents[1] / "config" / "cavity_bounds.json"
        bounds = load_cavity_bounds(cfg)
        self.assertEqual(bounds.bounds_version, "cavity_2026_r2")
        self.assertEqual(bounds.min_heritage_wood_age, 80)
        self.assertIn("century_cedar", bounds.heritage_wood_grades)

    def test_sparse_telemetry_with_many_sentinels_is_downweighted(self) -> None:
        sparse = SoundboardCandidate(
            instrument_id="qin_sparse",
            bench_id="suzhou_east",
            craft_version="tang_v2026_04",
            string_slot=1,
            candidate_gauge_id="tai_gu_1",
            lacquer_epoch_ms=1000,
            panel_thickness_mm=12.0,
            arch_camber_mm=-999.0,
            cavity_volume_cc=2500.0,
            silk_strands=-999.0,
            twist_turns_per_m=None,
            silk_tension_n=36.0,
            humidity_rh_pct=-999.0,
            overtone_q_factor=92.0,
            sustain_sec=None,
        )
        vecs = _prepare_vectors([_cand("qin_ok"), sparse])
        shield = SoundboardWarpShield(CavityPhysicalBounds.default())
        res = shield.adjudicate(vecs)
        by_id = {item.vector.instrument_id: item for item in res.items}
        self.assertEqual(by_id["qin_sparse"].disposition, "downweighted_outlier")
        self.assertEqual(by_id["qin_sparse"].reason, "sparse_acoustic_telemetry")
        with self.assertRaises(WarpShieldError):
            load_cavity_bounds(Path(__file__).resolve().parents[1] / "config" / "string_gauges.json")


if __name__ == "__main__":
    unittest.main()
