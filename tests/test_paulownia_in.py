"""Unit tests for paulownia soundboard ingestion, window clipping, and slot masking."""

from __future__ import annotations

import unittest
from pathlib import Path

from guqin_silk_rank.paulownia_in import (
    LacquerWindowSpec,
    PaulowniaIngestService,
    SoundboardCandidate,
    WorkshopPayloadError,
    load_gauge_catalog,
    parse_candidate_record,
)


def _sample_candidate(
    inst_id: str = "qin_01",
    bench_id: str = "suzhou_east",
    craft_version: str = "tang_v2026_04",
    slot: int = 1,
    gauge_id: str = "tai_gu_1",
    epoch_ms: int = 1000,
    is_padding: bool = False,
) -> SoundboardCandidate:
    return SoundboardCandidate(
        instrument_id=inst_id,
        bench_id=bench_id,
        craft_version=craft_version,
        string_slot=slot,
        candidate_gauge_id=gauge_id,
        lacquer_epoch_ms=epoch_ms,
        panel_thickness_mm=12.4,
        arch_camber_mm=8.1,
        cavity_volume_cc=2600.0,
        silk_strands=108.0,
        twist_turns_per_m=142.0,
        silk_tension_n=36.2,
        humidity_rh_pct=51.0,
        overtone_q_factor=96.0,
        sustain_sec=5.8,
        is_padding=is_padding,
        target_relevance=0.82,
    )


class TestPaulowniaIngest(unittest.TestCase):
    def test_lacquer_window_half_open_boundary_clipping(self) -> None:
        svc = PaulowniaIngestService()
        window = LacquerWindowSpec(start_ms=1000, end_ms=2000)
        records = [
            _sample_candidate(inst_id="qin_early", epoch_ms=999),
            _sample_candidate(inst_id="qin_start", epoch_ms=1000),
            _sample_candidate(inst_id="qin_mid", epoch_ms=1500),
            _sample_candidate(inst_id="qin_end_exact", epoch_ms=2000),
            _sample_candidate(inst_id="qin_late", epoch_ms=2500),
        ]
        batch = svc.ingest(records, window=window, expected_craft_version="tang_v2026_04")
        active_ids = [r.candidate.instrument_id for r in batch.active_records]
        self.assertEqual(active_ids, ["qin_mid", "qin_start"])
        self.assertEqual(batch.stats.window_too_early, 1)
        self.assertEqual(batch.stats.window_expired, 2)

    def test_padding_and_empty_string_slots_are_masked(self) -> None:
        svc = PaulowniaIngestService()
        records = [
            _sample_candidate(inst_id="qin_ok", slot=3, gauge_id="jin_hui_3"),
            _sample_candidate(inst_id="", slot=0, gauge_id="", is_padding=True),
            _sample_candidate(inst_id="qin_bad_slot", slot=8, gauge_id="tai_gu_1"),
            _sample_candidate(inst_id="qin_empty_gauge", slot=2, gauge_id="   "),
        ]
        batch = svc.ingest(records, expected_craft_version="tang_v2026_04")
        self.assertEqual(batch.stats.active_count, 1)
        self.assertEqual(batch.stats.padding_masked, 1)
        self.assertEqual(batch.stats.empty_slot_masked, 2)
        self.assertEqual(batch.active_records[0].candidate.instrument_id, "qin_ok")

    def test_canonical_sorting_and_micro_batch_slicing_are_order_invariant(self) -> None:
        svc = PaulowniaIngestService()
        items = [
            _sample_candidate(inst_id="qin_b", slot=2, gauge_id="qing_shang_2", bench_id="yangzhou"),
            _sample_candidate(inst_id="qin_a", slot=1, gauge_id="zhong_he_1", bench_id="suzhou"),
            _sample_candidate(inst_id="qin_a", slot=1, gauge_id="tai_gu_1", bench_id="suzhou"),
            _sample_candidate(inst_id="qin_c", slot=3, gauge_id="jin_hui_3", bench_id="hangzhou"),
        ]
        fwd = svc.ingest(items)
        rev = svc.ingest(list(reversed(items)))
        self.assertEqual(
            [r.canonical_key for r in fwd.active_records],
            [r.canonical_key for r in rev.active_records],
        )
        chunks = svc.slice_micro_batches(fwd.active_records, batch_size=2)
        self.assertEqual([len(c) for c in chunks], [2, 2])
        benches = svc.partition_by_bench(fwd.active_records)
        self.assertEqual(sorted(benches.keys()), ["hangzhou", "suzhou", "yangzhou"])

    def test_rejects_mixed_craft_versions_in_single_batch(self) -> None:
        svc = PaulowniaIngestService()
        items = [
            _sample_candidate(inst_id="qin_1", craft_version="tang_v2026_04"),
            _sample_candidate(inst_id="qin_2", craft_version="song_v2026_05"),
        ]
        with self.assertRaises(WorkshopPayloadError):
            svc.ingest(items)

    def test_parse_candidate_record_rejects_malformed_types(self) -> None:
        valid_payload = {
            "instrument_id": "qin_10",
            "bench_id": "suzhou_east",
            "craft_version": "tang_v2026_04",
            "string_slot": 1,
            "candidate_gauge_id": "tai_gu_1",
            "lacquer_epoch_ms": 1760000000000,
            "panel_thickness_mm": 12.1,
        }
        parsed = parse_candidate_record(valid_payload)
        self.assertEqual(parsed.instrument_id, "qin_10")

        bad_slot = dict(valid_payload, string_slot=True)
        with self.assertRaises(WorkshopPayloadError):
            parse_candidate_record(bad_slot)

        bad_num = dict(valid_payload, silk_tension_n="not_a_number")
        with self.assertRaises(WorkshopPayloadError):
            parse_candidate_record(bad_num)

    def test_load_gauge_catalog_reads_workshop_config(self) -> None:
        cfg = Path(__file__).resolve().parents[1] / "config" / "string_gauges.json"
        catalog = load_gauge_catalog(cfg)
        self.assertIn("tai_gu_1", catalog)
        self.assertEqual(catalog["long_yin_7"].string_slot, 7)
        self.assertGreaterEqual(len(catalog), 7)


if __name__ == "__main__":
    unittest.main()
