"""Pure standard-library HTTP diagnostic and ranking API for guqin silk-string selection."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from guqin_silk_rank.luthier_store.contracts import IdempotencyConflictError, OptimisticLockError
from guqin_silk_rank.paulownia_in.contracts import WorkshopPayloadError
from guqin_silk_rank.tension_norm.contracts import TensionScaleError
from guqin_silk_rank.timbre_rank.contracts import CraftVersionConflictError

from .pipeline import GuqinSilkPipeline, PipelineRunReport

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL ledger check"},
    {"method": "GET", "path": "/routes", "summary": "List available guqin ranking HTTP routes"},
    {"method": "POST", "path": "/guqin/strings/rank", "summary": "Ingest, fold, step, and rank silk-string candidates"},
    {"method": "GET", "path": "/guqin/store", "summary": "Inspect craft rules, receipts, and weight checkpoints"},
    {"method": "POST", "path": "/guqin/shards/retract", "summary": "Retract late workshop bench shard and roll back revision"},
    {"method": "POST", "path": "/guqin/rules", "summary": "Register or update a silk-string craft rule version"},
    {"method": "POST", "path": "/guqin/reconciliations/adjudicate", "summary": "Adjudicate whether a recorded reconciliation still authorizes version change"},
)


def serialize_run_report(report: PipelineRunReport) -> dict[str, Any]:
    """Convert PipelineRunReport to JSON-safe dictionary."""
    rec = report.reconciliation
    return {
        "batch_id": report.batch_id,
        "craft_version": report.craft_version,
        "replayed": report.replayed,
        "fold_digest": report.fold_digest,
        "active_count": report.active_count,
        "masked_count": report.masked_count,
        "quarantined_count": report.quarantined_count,
        "heritage_preserved_count": report.heritage_preserved_count,
        "weights_before_revision": report.weights_before_revision,
        "weights_after_revision": report.weights_after_revision,
        "weights": report.weights.as_float_dict(),
        "bias": round(float(report.weights.bias), 12),
        "craft_registered": report.craft_registered,
        "craft_active": report.craft_active,
        "official_weight_committed": report.official_weight_committed,
        "baseline_rank_digest": report.baseline_rank_digest,
        "baseline_revision": report.baseline_revision,
        "baseline_changed": report.baseline_changed,
        "prior_reconciliation_usable": report.prior_reconciliation_usable,
        "reconciliation": {
            "passed": rec.passed,
            "exact_rank_match": rec.exact_rank_match,
            "top1_agreement_rate": rec.top1_agreement_rate,
            "kendall_agreement_rate": rec.kendall_agreement_rate,
            "max_abs_score_residual": str(rec.max_abs_score_residual),
            "same_gauge_bench_swaps": list(rec.same_gauge_bench_swaps),
            "baseline_digest": rec.baseline_digest,
            "baseline_revision": rec.baseline_revision,
            "usable_for_version_change": rec.usable_for_version_change,
        },
        "ranked": [
            {
                "instrument_id": r.instrument_id, "string_slot": r.string_slot,
                "candidate_gauge_id": r.candidate_gauge_id, "bench_id": r.bench_id,
                "score": str(r.score), "rank": r.rank,
                "heritage_preserved": r.heritage_preserved, "quarantined": r.quarantined,
                "sample_weight": str(r.sample_weight),
            }
            for r in report.ranked
        ],
    }


class GuqinApiServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a synchronized GuqinSilkPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: GuqinSilkPipeline) -> None:
        self.pipeline = pipeline
        self.pipeline_lock = threading.Lock()
        super().__init__(server_address, GuqinRequestHandler)


class GuqinRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for guqin silk-string ranking and ledger operations."""

    server: GuqinApiServer

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        try:
            content_len = int(self.headers.get("Content-Length", "0").strip())
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if content_len <= 0:
            raise ValueError("Request body must be non-empty JSON")
        try:
            parsed = json.loads(self.rfile.read(content_len).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/healthz":
            with self.server.pipeline_lock:
                mode = self.server.pipeline.store.journal_mode
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "guqin_silk_rank", "journal_mode": mode})
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return
        if path == "/guqin/store":
            with self.server.pipeline_lock:
                snap = self.server.pipeline.store_snapshot()
            self._send_json(
                HTTPStatus.OK,
                {
                    "journal_mode": snap.journal_mode,
                    "rules": [
                        {"craft_version": r.craft_version, "description": r.description, "bounds_version": r.bounds_version, "active": r.active, "created_at_ms": r.created_at_ms}
                        for r in snap.rules
                    ],
                    "recent_receipts": [
                        {"batch_id": rc.batch_id, "craft_version": rc.craft_version, "bench_id": rc.bench_id, "status": rc.status, "record_count": rc.record_count, "active_weight": str(rc.active_weight), "fold_digest": rc.fold_digest, "checkpoint_revision": rc.checkpoint_revision}
                        for rc in snap.recent_receipts
                    ],
                    "latest_checkpoints": {
                        ver: {"revision": ck.weights.revision, "fold_digest": ck.fold_digest, "weights": ck.weights.as_float_dict(), "bias": round(float(ck.weights.bias), 12), "clipped": ck.weights.clipped}
                        for ver, ck in snap.latest_checkpoints.items()
                    },
                    "craft_baselines": {
                        ver: {"baseline_digest": bl.baseline_digest, "baseline_revision": bl.baseline_revision, "source_batch_id": bl.source_batch_id, "updated_at_ms": bl.updated_at_ms}
                        for ver, bl in snap.craft_baselines.items()
                    },
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if path == "/guqin/strings/rank":
                with self.server.pipeline_lock:
                    report = self.server.pipeline.run_raw_payload(body)
                self._send_json(HTTPStatus.OK, serialize_run_report(report))
                return
            if path == "/guqin/shards/retract":
                bench_id, craft_ver = str(body.get("bench_id", "")).strip(), str(body.get("craft_version", "")).strip()
                if not bench_id or not craft_ver:
                    raise ValueError("Fields 'bench_id' and 'craft_version' are required")
                rb = None if body.get("rollback_to_revision") is None else int(body["rollback_to_revision"])
                with self.server.pipeline_lock:
                    res = self.server.pipeline.retract_bench(bench_id, craft_ver, str(body.get("reason", "late_bench_correction")).strip(), rb)
                self._send_json(HTTPStatus.OK, {"bench_id": res.bench_id, "craft_version": res.craft_version, "retracted_batch_ids": list(res.retracted_batch_ids), "rolled_back_to_revision": res.rolled_back_to_revision, "reason": res.reason})
                return
            if path == "/guqin/rules":
                craft_ver, desc = str(body.get("craft_version", "")).strip(), str(body.get("description", "")).strip()
                if not craft_ver or not desc:
                    raise ValueError("Fields 'craft_version' and 'description' are required")
                bv = str(body["bounds_version"]) if body.get("bounds_version") else None
                with self.server.pipeline_lock:
                    rule = self.server.pipeline.register_rule(craft_ver, desc, bv, bool(body.get("active", True)))
                self._send_json(HTTPStatus.CREATED, {"craft_version": rule.craft_version, "description": rule.description, "bounds_version": rule.bounds_version, "active": rule.active, "created_at_ms": rule.created_at_ms})
                return
            if path == "/guqin/reconciliations/adjudicate":
                batch_id = str(body.get("batch_id", "")).strip()
                if not batch_id:
                    raise ValueError("Field 'batch_id' is required")
                with self.server.pipeline_lock:
                    try:
                        adj = self.server.pipeline.adjudicate_reconciliation(batch_id)
                    except KeyError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"No reconciliation recorded for batch '{batch_id}'"})
                        return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "batch_id": adj.batch_id,
                        "craft_version": adj.craft_version,
                        "usable_for_version_change": adj.usable_for_version_change,
                        "reconciliation_passed": adj.reconciliation_passed,
                        "baseline_digest": adj.baseline_digest,
                        "baseline_revision": adj.baseline_revision,
                        "current_baseline_digest": adj.current_baseline_digest,
                        "current_baseline_revision": adj.current_baseline_revision,
                        "reason": adj.reason,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (IdempotencyConflictError, OptimisticLockError, CraftVersionConflictError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (WorkshopPayloadError, TensionScaleError, ValueError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_http_server(host: str, port: int, db_path: str = ":memory:", config_dir: str | None = None) -> GuqinApiServer:
    """Instantiate a configured GuqinApiServer bound to host and port."""
    return GuqinApiServer((host, port), GuqinSilkPipeline(db_path=db_path, config_dir=config_dir))
