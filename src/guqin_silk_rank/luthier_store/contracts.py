"""Data contracts for SQLite WAL workshop ledger persistence and concurrency safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from guqin_silk_rank.timbre_rank.contracts import RankerWeights


class IdempotencyConflictError(RuntimeError):
    """Raised when the same batch_id is retried with a different payload digest."""


class RetractedBatchReplayError(IdempotencyConflictError):
    """Raised when a previously retracted batch is resubmitted; retraction is terminal."""


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write targets a stale craft revision."""


@dataclass(frozen=True)
class CraftRuleRecord:
    """Registered silk-string selection craft rule version."""

    craft_version: str
    description: str
    bounds_version: str
    active: bool
    created_at_ms: int


@dataclass(frozen=True)
class BatchReceiptRecord:
    """Idempotent execution receipt for an ingested and scored workshop batch."""

    batch_id: str
    craft_version: str
    bench_id: str
    payload_digest: str
    status: str
    record_count: int
    active_weight: Decimal
    fold_digest: str
    checkpoint_revision: int
    created_at_ms: int
    retracted_at_ms: int | None


@dataclass(frozen=True)
class BatchCommitResult:
    """Outcome of attempting to commit a batch receipt idempotently."""

    receipt: BatchReceiptRecord
    replayed: bool


@dataclass(frozen=True)
class WeightCheckpointRecord:
    """Persisted ranking weight snapshot stored in the workshop ledger."""

    weights: RankerWeights
    fold_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or faulty workshop bench shard."""

    bench_id: str
    craft_version: str
    retracted_batch_ids: tuple[str, ...]
    rolled_back_to_revision: int | None
    reason: str


@dataclass(frozen=True)
class ReconciliationLedgerRecord:
    """Persisted reconciliation outcome bound to the official baseline it was issued against."""

    batch_id: str
    craft_version: str
    baseline_digest: str
    baseline_revision: int
    passed: bool
    exact_rank_match: bool
    max_abs_score_residual: Decimal
    created_at_ms: int


@dataclass(frozen=True)
class CraftBaselineRecord:
    """Current official baseline ranking marker used for version-change adjudication."""

    craft_version: str
    baseline_digest: str
    baseline_revision: int
    source_batch_id: str
    updated_at_ms: int


@dataclass(frozen=True)
class LedgerSnapshot:
    """Summary view of the SQLite WAL ledger state for inspection endpoints."""

    journal_mode: str
    rules: tuple[CraftRuleRecord, ...]
    recent_receipts: tuple[BatchReceiptRecord, ...]
    latest_checkpoints: dict[str, WeightCheckpointRecord]
    craft_baselines: dict[str, CraftBaselineRecord] = field(default_factory=dict)
