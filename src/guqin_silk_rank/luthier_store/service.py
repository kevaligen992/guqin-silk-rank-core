"""SQLite WAL ledger supporting idempotent receipts, optimistic locks, and shard retraction."""

from __future__ import annotations

import json
import sqlite3
import time
from decimal import Decimal
from pathlib import Path

from guqin_silk_rank.timbre_rank.contracts import RankerWeights

from .contracts import (
    BatchCommitResult,
    BatchReceiptRecord,
    CraftBaselineRecord,
    CraftRuleRecord,
    IdempotencyConflictError,
    LedgerSnapshot,
    OptimisticLockError,
    ReconciliationLedgerRecord,
    RetractedBatchReplayError,
    RetractionResult,
    WeightCheckpointRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS craft_rules (
    craft_version TEXT PRIMARY KEY, description TEXT NOT NULL,
    bounds_version TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_receipts (
    batch_id TEXT PRIMARY KEY, craft_version TEXT NOT NULL, bench_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL, status TEXT NOT NULL, record_count INTEGER NOT NULL,
    active_weight TEXT NOT NULL, fold_digest TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER
);
CREATE TABLE IF NOT EXISTS weight_checkpoints (
    craft_version TEXT NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL,
    bias_str TEXT NOT NULL, updated_from_weight TEXT NOT NULL, gradient_norm TEXT NOT NULL,
    clipped INTEGER NOT NULL, fold_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
    PRIMARY KEY (craft_version, revision)
);
CREATE TABLE IF NOT EXISTS shard_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, bench_id TEXT NOT NULL,
    craft_version TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL, event_ts_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS reconciliation_ledger (
    batch_id TEXT PRIMARY KEY, craft_version TEXT NOT NULL,
    baseline_digest TEXT NOT NULL, baseline_revision INTEGER NOT NULL,
    passed INTEGER NOT NULL, exact_rank_match INTEGER NOT NULL,
    max_abs_score_residual TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS craft_baselines (
    craft_version TEXT PRIMARY KEY, baseline_digest TEXT NOT NULL,
    baseline_revision INTEGER NOT NULL, source_batch_id TEXT NOT NULL, updated_at_ms INTEGER NOT NULL
);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


class LuthierLedgerStore:
    """Thread-safe SQLite WAL ledger for craft versions, batch deduplication, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        mode_row = cur.execute("PRAGMA journal_mode = WAL;").fetchone()
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "LuthierLedgerStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def register_craft_rule(
        self, craft_version: str, description: str, bounds_version: str, active: bool = True
    ) -> CraftRuleRecord:
        """Create or update a craft rule version record in the ledger."""
        ts = _now_ms()
        with self._conn:
            self._conn.execute(
                "INSERT INTO craft_rules VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(craft_version) DO UPDATE SET description=excluded.description, bounds_version=excluded.bounds_version, active=excluded.active",
                (craft_version, description, bounds_version, int(active), ts),
            )
        row = self._conn.execute("SELECT * FROM craft_rules WHERE craft_version = ?", (craft_version,)).fetchone()
        return CraftRuleRecord(row["craft_version"], row["description"], row["bounds_version"], bool(row["active"]), int(row["created_at_ms"]))

    def get_craft_rule(self, craft_version: str) -> CraftRuleRecord | None:
        """Fetch a registered craft rule, or None when the craft version was never registered."""
        row = self._conn.execute("SELECT * FROM craft_rules WHERE craft_version = ?", (craft_version,)).fetchone()
        if row is None:
            return None
        return CraftRuleRecord(row["craft_version"], row["description"], row["bounds_version"], bool(row["active"]), int(row["created_at_ms"]))

    def _row_to_ckpt(self, row: sqlite3.Row) -> WeightCheckpointRecord:
        weights = RankerWeights(
            row["craft_version"],
            int(row["revision"]),
            tuple(Decimal(v) for v in json.loads(row["weights_json"])),
            Decimal(row["bias_str"]),
            Decimal(row["updated_from_weight"]),
            Decimal(row["gradient_norm"]),
            bool(row["clipped"]),
        )
        return WeightCheckpointRecord(weights, row["fold_digest"], int(row["created_at_ms"]))

    def _row_to_receipt(self, row: sqlite3.Row) -> BatchReceiptRecord:
        return BatchReceiptRecord(
            row["batch_id"], row["craft_version"], row["bench_id"], row["payload_digest"], row["status"],
            int(row["record_count"]), Decimal(row["active_weight"]), row["fold_digest"], int(row["checkpoint_revision"]),
            int(row["created_at_ms"]), None if row["retracted_at_ms"] is None else int(row["retracted_at_ms"]),
        )

    def get_latest_checkpoint(self, craft_version: str) -> WeightCheckpointRecord | None:
        """Fetch highest-revision weight checkpoint for the specified craft version."""
        row = self._conn.execute(
            "SELECT * FROM weight_checkpoints WHERE craft_version = ? ORDER BY revision DESC LIMIT 1",
            (craft_version,),
        ).fetchone()
        return None if row is None else self._row_to_ckpt(row)

    def save_checkpoint(self, weights: RankerWeights, expected_revision: int, fold_digest: str) -> WeightCheckpointRecord:
        """Persist ranking checkpoint with optimistic lock verification on revision."""
        ts = _now_ms()
        with self._conn:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(revision), -1) AS max_rev FROM weight_checkpoints WHERE craft_version = ?",
                (weights.craft_version,),
            ).fetchone()
            cur_rev = int(row["max_rev"])
            effective = 0 if cur_rev == -1 else cur_rev
            if effective != expected_revision:
                raise OptimisticLockError(
                    f"Optimistic lock conflict for '{weights.craft_version}': expected rev {expected_revision}, got {effective}"
                )
            if weights.revision <= cur_rev:
                raise OptimisticLockError(f"New revision {weights.revision} must exceed {cur_rev}")
            self._conn.execute(
                "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    weights.craft_version, weights.revision, json.dumps([str(v) for v in weights.weights]),
                    str(weights.bias), str(weights.updated_from_weight), str(weights.gradient_norm),
                    int(weights.clipped), fold_digest, ts,
                ),
            )
        return WeightCheckpointRecord(weights, fold_digest, ts)

    def commit_batch_receipt(
        self,
        batch_id: str,
        craft_version: str,
        bench_id: str,
        payload_digest: str,
        record_count: int,
        active_weight: Decimal,
        fold_digest: str,
        checkpoint_revision: int,
    ) -> BatchCommitResult:
        """Idempotently record a batch execution receipt; reject conflicting digests."""
        existing = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        if existing is not None:
            if existing["status"] == "RETRACTED":
                raise RetractedBatchReplayError(
                    f"Batch '{batch_id}' was retracted (craft '{existing['craft_version']}', bench '{existing['bench_id']}') "
                    "and cannot be replayed or take effect again"
                )
            if existing["payload_digest"] != payload_digest:
                raise IdempotencyConflictError(
                    f"Batch '{batch_id}' digest conflict: '{existing['payload_digest']}' != '{payload_digest}'"
                )
            return BatchCommitResult(self._row_to_receipt(existing), replayed=True)

        ts = _now_ms()
        with self._conn:
            self._conn.execute(
                "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, NULL)",
                (batch_id, craft_version, bench_id, payload_digest, record_count, str(active_weight), fold_digest, checkpoint_revision, ts),
            )
            self._conn.execute(
                "INSERT INTO shard_events (batch_id, bench_id, craft_version, action, reason, event_ts_ms) VALUES (?, ?, ?, 'COMMIT', 'batch_accepted', ?)",
                (batch_id, bench_id, craft_version, ts),
            )
        row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        return BatchCommitResult(self._row_to_receipt(row), replayed=False)

    def retract_bench_shard(
        self, bench_id: str, craft_version: str, reason: str, rollback_to_revision: int | None = None
    ) -> RetractionResult:
        """Retract committed receipts for a workshop bench and optionally roll back checkpoints."""
        ts = _now_ms()
        esc = bench_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        bench_clause = "(bench_id = ? OR bench_id LIKE ? ESCAPE '\\' OR bench_id LIKE ? ESCAPE '\\' OR bench_id LIKE ? ESCAPE '\\')"
        rows = self._conn.execute(
            f"SELECT batch_id FROM batch_receipts WHERE {bench_clause} AND craft_version = ? AND status = 'COMMITTED' ORDER BY created_at_ms ASC, batch_id ASC",
            (bench_id, f"{esc},%", f"%,{esc}", f"%,{esc},%", craft_version),
        ).fetchall()
        batch_ids = tuple(r["batch_id"] for r in rows)
        with self._conn:
            for bid in batch_ids:
                self._conn.execute("UPDATE batch_receipts SET status='RETRACTED', retracted_at_ms=? WHERE batch_id=?", (ts, bid))
                self._conn.execute(
                    "INSERT INTO shard_events (batch_id, bench_id, craft_version, action, reason, event_ts_ms) VALUES (?, ?, ?, 'RETRACT', ?, ?)",
                    (bid, bench_id, craft_version, reason, ts),
                )
            if batch_ids:
                marks = ",".join("?" for _ in batch_ids)
                self._conn.execute(f"DELETE FROM reconciliation_ledger WHERE batch_id IN ({marks})", batch_ids)
                self._conn.execute(
                    f"DELETE FROM craft_baselines WHERE craft_version = ? AND source_batch_id IN ({marks})",
                    (craft_version, *batch_ids),
                )
            if rollback_to_revision is not None:
                self._conn.execute(
                    "DELETE FROM weight_checkpoints WHERE craft_version = ? AND revision > ?",
                    (craft_version, rollback_to_revision),
                )
        latest = self.get_latest_checkpoint(craft_version)
        eff_rev = latest.weights.revision if latest is not None else 0
        return RetractionResult(bench_id, craft_version, batch_ids, eff_rev if rollback_to_revision is not None else None, reason)

    def record_reconciliation(
        self,
        batch_id: str,
        craft_version: str,
        baseline_digest: str,
        baseline_revision: int,
        passed: bool,
        exact_rank_match: bool,
        max_abs_score_residual: Decimal,
    ) -> ReconciliationLedgerRecord:
        """Persist the reconciliation outcome for a committed batch, idempotent by batch_id."""
        ts = _now_ms()
        with self._conn:
            self._conn.execute(
                "INSERT INTO reconciliation_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(batch_id) DO NOTHING",
                (batch_id, craft_version, baseline_digest, baseline_revision, int(passed), int(exact_rank_match), str(max_abs_score_residual), ts),
            )
        rec = self.get_reconciliation_record(batch_id)
        assert rec is not None
        return rec

    def get_reconciliation_record(self, batch_id: str) -> ReconciliationLedgerRecord | None:
        """Fetch the persisted reconciliation record for a batch, or None if never recorded."""
        row = self._conn.execute("SELECT * FROM reconciliation_ledger WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return ReconciliationLedgerRecord(
            row["batch_id"], row["craft_version"], row["baseline_digest"], int(row["baseline_revision"]),
            bool(row["passed"]), bool(row["exact_rank_match"]), Decimal(row["max_abs_score_residual"]), int(row["created_at_ms"]),
        )

    def upsert_craft_baseline(
        self, craft_version: str, baseline_digest: str, baseline_revision: int, source_batch_id: str
    ) -> CraftBaselineRecord:
        """Replace the official baseline ranking marker for a craft version."""
        ts = _now_ms()
        with self._conn:
            self._conn.execute(
                "INSERT INTO craft_baselines VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(craft_version) DO UPDATE SET baseline_digest=excluded.baseline_digest, "
                "baseline_revision=excluded.baseline_revision, source_batch_id=excluded.source_batch_id, "
                "updated_at_ms=excluded.updated_at_ms",
                (craft_version, baseline_digest, baseline_revision, source_batch_id, ts),
            )
        rec = self.get_craft_baseline(craft_version)
        assert rec is not None
        return rec

    def get_craft_baseline(self, craft_version: str) -> CraftBaselineRecord | None:
        """Fetch the current official baseline ranking marker for a craft version."""
        row = self._conn.execute("SELECT * FROM craft_baselines WHERE craft_version = ?", (craft_version,)).fetchone()
        if row is None:
            return None
        return CraftBaselineRecord(
            row["craft_version"], row["baseline_digest"], int(row["baseline_revision"]), row["source_batch_id"], int(row["updated_at_ms"])
        )

    def snapshot(self, limit: int = 25) -> LedgerSnapshot:
        """Return structured ledger view of rules, recent receipts, and latest checkpoints."""
        rules = tuple(
            CraftRuleRecord(r["craft_version"], r["description"], r["bounds_version"], bool(r["active"]), int(r["created_at_ms"]))
            for r in self._conn.execute("SELECT * FROM craft_rules ORDER BY craft_version ASC").fetchall()
        )
        receipts = tuple(
            self._row_to_receipt(r)
            for r in self._conn.execute("SELECT * FROM batch_receipts ORDER BY created_at_ms DESC, batch_id ASC LIMIT ?", (limit,)).fetchall()
        )
        ckpts: dict[str, WeightCheckpointRecord] = {}
        for row in self._conn.execute("SELECT DISTINCT craft_version FROM weight_checkpoints ORDER BY craft_version ASC").fetchall():
            ckpt = self.get_latest_checkpoint(row["craft_version"])
            if ckpt is not None:
                ckpts[row["craft_version"]] = ckpt
        baselines: dict[str, CraftBaselineRecord] = {}
        for row in self._conn.execute("SELECT craft_version FROM craft_baselines ORDER BY craft_version ASC").fetchall():
            baseline = self.get_craft_baseline(row["craft_version"])
            if baseline is not None:
                baselines[row["craft_version"]] = baseline
        return LedgerSnapshot(self._journal_mode, rules, receipts, ckpts, baselines)
