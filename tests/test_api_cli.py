"""Integration tests for HTTP diagnostic API and CLI entrypoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from guqin_silk_rank.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from guqin_silk_rank.http_api import create_http_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmp.name) / "api_ledger.sqlite3")
        self._server = create_http_server("127.0.0.1", 0, db_path=self._db_path)
        self._port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()
        self._base = f"http://127.0.0.1:{self._port}"

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._server.pipeline.close()
        self._thread.join(timeout=2)
        self._tmp.cleanup()

    def _sample_rank_request(self, batch_id: str = "api_b1") -> dict:
        return {
            "batch_id": batch_id,
            "craft_version": "tang_v2026_04",
            "micro_batch_size": 2,
            "window": {"start_ms": 1760000000000, "end_ms": 1760000090000},
            "candidates": [
                {
                    "instrument_id": "qin_api_01",
                    "bench_id": "suzhou_east",
                    "craft_version": "tang_v2026_04",
                    "string_slot": 1,
                    "candidate_gauge_id": "tai_gu_1",
                    "lacquer_epoch_ms": 1760000001000,
                    "panel_thickness_mm": 12.2,
                    "arch_camber_mm": 8.3,
                    "cavity_volume_cc": 2650.0,
                    "silk_strands": 108,
                    "twist_turns_per_m": 142.0,
                    "silk_tension_n": 36.4,
                    "humidity_rh_pct": 51.0,
                    "overtone_q_factor": 98.0,
                    "sustain_sec": 6.1,
                    "target_relevance": 0.85,
                },
                {
                    "instrument_id": "qin_api_01",
                    "bench_id": "suzhou_east",
                    "craft_version": "tang_v2026_04",
                    "string_slot": 1,
                    "candidate_gauge_id": "zhong_he_1",
                    "lacquer_epoch_ms": 1760000002000,
                    "panel_thickness_mm": 12.2,
                    "arch_camber_mm": 8.3,
                    "cavity_volume_cc": 2650.0,
                    "silk_strands": 120,
                    "twist_turns_per_m": 148.5,
                    "silk_tension_n": 39.2,
                    "humidity_rh_pct": 51.0,
                    "overtone_q_factor": 112.0,
                    "sustain_sec": 6.8,
                    "target_relevance": 0.91,
                },
            ],
        }

    def test_healthz_and_routes_endpoints(self) -> None:
        st_h, body_h = _http_json(f"{self._base}/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["journal_mode"], "wal")

        st_r, body_r = _http_json(f"{self._base}/routes")
        self.assertEqual(st_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertIn("/guqin/strings/rank", paths)
        self.assertIn("/guqin/shards/retract", paths)

    def test_rank_endpoint_idempotency_and_store_inspection(self) -> None:
        payload = self._sample_rank_request("api_batch_01")
        st1, r1 = _http_json(f"{self._base}/guqin/strings/rank", "POST", payload)
        self.assertEqual(st1, 200)
        self.assertFalse(r1["replayed"])
        self.assertTrue(r1["reconciliation"]["passed"])
        self.assertEqual(len(r1["ranked"]), 2)

        st2, r2 = _http_json(f"{self._base}/guqin/strings/rank", "POST", payload)
        self.assertEqual(st2, 200)
        self.assertTrue(r2["replayed"])
        self.assertEqual(r1["fold_digest"], r2["fold_digest"])

        st_s, store_body = _http_json(f"{self._base}/guqin/store")
        self.assertEqual(st_s, 200)
        self.assertEqual(len(store_body["recent_receipts"]), 1)
        self.assertIn("tang_v2026_04", store_body["latest_checkpoints"])

    def test_rules_and_retract_endpoints(self) -> None:
        st_rule, rule_body = _http_json(
            f"{self._base}/guqin/rules",
            "POST",
            {"craft_version": "song_v2026_05", "description": "Song-style slender panel rule"},
        )
        self.assertEqual(st_rule, 201)
        self.assertEqual(rule_body["craft_version"], "song_v2026_05")

        _http_json(f"{self._base}/guqin/strings/rank", "POST", self._sample_rank_request("api_batch_ret"))
        st_ret, ret_body = _http_json(
            f"{self._base}/guqin/shards/retract",
            "POST",
            {
                "bench_id": "suzhou_east",
                "craft_version": "tang_v2026_04",
                "reason": "lacquer_humidity_drift",
                "rollback_to_revision": 0,
            },
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_body["retracted_batch_ids"], ["api_batch_ret"])
        self.assertEqual(ret_body["rolled_back_to_revision"], 0)

    def test_malformed_and_conflicting_requests_return_400_and_409(self) -> None:
        st_bad, _ = _http_json(f"{self._base}/guqin/strings/rank", "POST", {"batch_id": ""})
        self.assertEqual(st_bad, 400)

        p1 = self._sample_rank_request("conflict_b")
        _http_json(f"{self._base}/guqin/strings/rank", "POST", p1)
        p2 = self._sample_rank_request("conflict_b")
        p2["candidates"][0]["silk_tension_n"] = 41.0
        st_conflict, _ = _http_json(f"{self._base}/guqin/strings/rank", "POST", p2)
        self.assertEqual(st_conflict, 409)

    def test_cli_demo_and_fault_replay_pass(self) -> None:
        demo = run_demo_command()
        self.assertTrue(demo["five_state_parity"]["all_passed"])
        self.assertGreater(demo["batch_summary"]["heritage_preserved_count"], 0)
        self.assertGreater(demo["batch_summary"]["quarantined_count"], 0)

        fault = run_fault_replay_command()
        self.assertTrue(fault["all_drills_passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        bench = run_bench_command(instruments=40, batch_size=8)
        self.assertEqual(bench["instruments"], 40)
        self.assertGreater(bench["throughput_cps"], 0.0)
        self.assertGreater(bench["peak_kb"], 0.0)
        self.assertGreaterEqual(bench["p95_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
