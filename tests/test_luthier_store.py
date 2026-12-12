"""Unit tests for SQLite WAL ledger, idempotent receipts, optimistic locking, and retraction."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from guqin_silk_rank.luthier_store import (
    IdempotencyConflictError,
    LuthierLedgerStore,
    OptimisticLockError,
    RetractedBatchReplayError,
)
from guqin_silk_rank.timbre_rank import RankerWeights


class TestLuthierStore(unittest.TestCase):
    def test_sqlite_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "workshop_ledger.sqlite3"
            with LuthierLedgerStore(db_file) as store:
                self.assertEqual(store.journal_mode, "wal")
                rule = store.register_craft_rule("tang_v2026_04", "Tang rule", "cavity_2026_r2")
                self.assertEqual(rule.craft_version, "tang_v2026_04")

    def test_idempotent_batch_receipt_replays_cleanly_and_blocks_digest_conflict(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            first = store.commit_batch_receipt(
                batch_id="batch_100",
                craft_version="tang_v2026_04",
                bench_id="suzhou_east",
                payload_digest="sha256_aaa",
                record_count=12,
                active_weight=Decimal("10.5"),
                fold_digest="fold_xyz",
                checkpoint_revision=1,
            )
            self.assertFalse(first.replayed)

            replay = store.commit_batch_receipt(
                batch_id="batch_100",
                craft_version="tang_v2026_04",
                bench_id="suzhou_east",
                payload_digest="sha256_aaa",
                record_count=12,
                active_weight=Decimal("10.5"),
                fold_digest="fold_xyz",
                checkpoint_revision=1,
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.receipt.fold_digest, "fold_xyz")

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch_receipt(
                    batch_id="batch_100",
                    craft_version="tang_v2026_04",
                    bench_id="suzhou_east",
                    payload_digest="sha256_tampered",
                    record_count=12,
                    active_weight=Decimal("10.5"),
                    fold_digest="fold_xyz",
                    checkpoint_revision=1,
                )

    def test_optimistic_lock_prevents_stale_checkpoint_overwrite(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            w0 = RankerWeights.initial("tang_v2026_04")
            w1 = RankerWeights(
                craft_version=w0.craft_version,
                revision=1,
                weights=w0.weights,
                bias=Decimal("0.51"),
            )
            w2_stale = RankerWeights(
                craft_version=w0.craft_version,
                revision=2,
                weights=w0.weights,
                bias=Decimal("0.52"),
            )
            store.save_checkpoint(w1, expected_revision=0, fold_digest="fold_1")
            with self.assertRaises(OptimisticLockError):
                store.save_checkpoint(w2_stale, expected_revision=0, fold_digest="fold_stale")
            saved = store.save_checkpoint(w2_stale, expected_revision=1, fold_digest="fold_2")
            self.assertEqual(saved.weights.revision, 2)

    def test_late_bench_retraction_marks_receipts_and_rolls_back_checkpoint_revision(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            w0 = RankerWeights.initial("tang_v2026_04")
            w1 = RankerWeights("tang_v2026_04", 1, w0.weights, Decimal("0.51"))
            w2 = RankerWeights("tang_v2026_04", 2, w0.weights, Decimal("0.53"))
            store.save_checkpoint(w1, expected_revision=0, fold_digest="f1")
            store.save_checkpoint(w2, expected_revision=1, fold_digest="f2")
            store.commit_batch_receipt(
                "b_ok", "tang_v2026_04", "suzhou_east", "d1", 8, Decimal("8"), "f1", 1
            )
            store.commit_batch_receipt(
                "b_bad", "tang_v2026_04", "yangzhou_north", "d2", 8, Decimal("8"), "f2", 2
            )

            res = store.retract_bench_shard(
                bench_id="yangzhou_north",
                craft_version="tang_v2026_04",
                reason="pickup_calibration_drift",
                rollback_to_revision=1,
            )
            self.assertEqual(res.retracted_batch_ids, ("b_bad",))
            self.assertEqual(res.rolled_back_to_revision, 1)
            latest = store.get_latest_checkpoint("tang_v2026_04")
            assert latest is not None
            self.assertEqual(latest.weights.revision, 1)

    def test_snapshot_reports_rules_receipts_and_latest_checkpoints(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.register_craft_rule("tang_v2026_04", "Tang", "cavity_2026_r2")
            store.register_craft_rule("song_v2026_05", "Song", "cavity_2026_r2")
            w1 = RankerWeights("tang_v2026_04", 1, RankerWeights.initial("tang_v2026_04").weights, Decimal("0.49"))
            store.save_checkpoint(w1, expected_revision=0, fold_digest="fd_1")
            store.commit_batch_receipt("b1", "tang_v2026_04", "suzhou_east", "dg1", 4, Decimal("4"), "fd_1", 1)

            snap = store.snapshot()
            self.assertEqual(len(snap.rules), 2)
            self.assertEqual(len(snap.recent_receipts), 1)
            self.assertIn("tang_v2026_04", snap.latest_checkpoints)

    def test_checkpoint_persists_decimal_precision_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.sqlite3"
            precise_bias = Decimal("0.123456789012345678901234")
            w0 = RankerWeights.initial("tang_v2026_04")
            w1 = RankerWeights("tang_v2026_04", 1, w0.weights, precise_bias, Decimal("12.25"), Decimal("0.42"), True)
            with LuthierLedgerStore(db_file) as store:
                store.save_checkpoint(w1, expected_revision=0, fold_digest="fd_persist")
            with LuthierLedgerStore(db_file) as reopened:
                loaded = reopened.get_latest_checkpoint("tang_v2026_04")
                assert loaded is not None
                self.assertEqual(loaded.weights.bias, precise_bias)
                self.assertTrue(loaded.weights.clipped)

    def test_retracted_batch_replay_rejected_and_persistent_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "retract.sqlite3"
            with LuthierLedgerStore(db_file) as store:
                store.commit_batch_receipt(
                    "b_retract", "tang_v2026_04", "suzhou_east", "dg_1", 6, Decimal("6"), "fold_1", 1
                )
                res = store.retract_bench_shard("suzhou_east", "tang_v2026_04", "humidity_drift")
                self.assertEqual(res.retracted_batch_ids, ("b_retract",))
                with self.assertRaises(RetractedBatchReplayError):
                    store.commit_batch_receipt(
                        "b_retract", "tang_v2026_04", "suzhou_east", "dg_1", 6, Decimal("6"), "fold_1", 1
                    )
                # RetractedBatchReplayError is an IdempotencyConflictError for HTTP 409 mapping
                with self.assertRaises(IdempotencyConflictError):
                    store.commit_batch_receipt(
                        "b_retract", "tang_v2026_04", "suzhou_east", "dg_1", 6, Decimal("6"), "fold_1", 1
                    )
            with LuthierLedgerStore(db_file) as reopened:
                with self.assertRaises(RetractedBatchReplayError):
                    reopened.commit_batch_receipt(
                        "b_retract", "tang_v2026_04", "suzhou_east", "dg_1", 6, Decimal("6"), "fold_1", 1
                    )
                # a fresh batch on the same bench still commits normally
                fresh = reopened.commit_batch_receipt(
                    "b_fresh", "tang_v2026_04", "suzhou_east", "dg_2", 6, Decimal("6"), "fold_2", 1
                )
                self.assertFalse(fresh.replayed)

    def test_retraction_matches_bench_within_multi_bench_receipts(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.commit_batch_receipt(
                "b_multi", "tang_v2026_04", "suzhou_east,yangzhou_north", "dg_m", 8, Decimal("8"), "fold_m", 1
            )
            res = store.retract_bench_shard("yangzhou_north", "tang_v2026_04", "late_shard")
            self.assertEqual(res.retracted_batch_ids, ("b_multi",))
            with self.assertRaises(RetractedBatchReplayError):
                store.commit_batch_receipt(
                    "b_multi", "tang_v2026_04", "suzhou_east,yangzhou_north", "dg_m", 8, Decimal("8"), "fold_m", 1
                )

    def test_reconciliation_ledger_and_craft_baseline_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "recon.sqlite3"
            with LuthierLedgerStore(db_file) as store:
                rec = store.record_reconciliation("b1", "tang_v2026_04", "digest_a", 3, True, True, Decimal("0"))
                self.assertTrue(rec.passed)
                store.record_reconciliation("b1", "tang_v2026_04", "digest_a", 3, True, True, Decimal("0"))
                base = store.upsert_craft_baseline("tang_v2026_04", "digest_a", 3, "b1")
                self.assertEqual(base.source_batch_id, "b1")
            with LuthierLedgerStore(db_file) as reopened:
                loaded = reopened.get_reconciliation_record("b1")
                assert loaded is not None
                self.assertEqual(loaded.baseline_digest, "digest_a")
                self.assertEqual(loaded.baseline_revision, 3)
                base = reopened.get_craft_baseline("tang_v2026_04")
                assert base is not None
                self.assertEqual(base.baseline_digest, "digest_a")
                self.assertIsNone(reopened.get_reconciliation_record("unknown"))
                self.assertIsNone(reopened.get_craft_baseline("song_v2026_05"))

    def test_retraction_voids_reconciliation_and_baseline_of_retracted_batches(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.commit_batch_receipt("b1", "tang_v2026_04", "suzhou_east", "dg1", 4, Decimal("4"), "f1", 1)
            store.record_reconciliation("b1", "tang_v2026_04", "digest_1", 1, True, True, Decimal("0"))
            store.upsert_craft_baseline("tang_v2026_04", "digest_1", 1, "b1")
            store.retract_bench_shard("suzhou_east", "tang_v2026_04", "drift", rollback_to_revision=None)
            self.assertIsNone(store.get_reconciliation_record("b1"))
            self.assertIsNone(store.get_craft_baseline("tang_v2026_04"))


if __name__ == "__main__":
    unittest.main()
