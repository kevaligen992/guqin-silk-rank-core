"""Data contracts for guqin paulownia soundboard and silk-string batch ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_SLOTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)


class WorkshopPayloadError(ValueError):
    """Raised when an incoming workshop candidate payload violates contract rules."""


@dataclass(frozen=True)
class StringGaugeEntry:
    """Reference specification for a silk string gauge from workshop config."""

    gauge_id: str
    string_slot: int
    silk_strands: int
    twist_turns_per_m: float
    nominal_tension_n: float
    diameter_mm: float
    glue_ratio: float


@dataclass(frozen=True)
class LacquerWindowSpec:
    """Half-open lacquer curing and tuning acceptance window [start_ms, end_ms)."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise WorkshopPayloadError(
                f"Lacquer window end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})"
            )

    def classify_epoch(self, lacquer_epoch_ms: int) -> str:
        """Return 'accepted', 'too_early', or 'window_expired' under [start, end)."""
        if lacquer_epoch_ms < self.start_ms:
            return "too_early"
        if lacquer_epoch_ms >= self.end_ms:
            return "window_expired"
        return "accepted"


@dataclass(frozen=True)
class SoundboardCandidate:
    """Raw acoustic and physical measurement for one soundboard + silk-string pairing."""

    instrument_id: str
    bench_id: str
    craft_version: str
    string_slot: int
    candidate_gauge_id: str
    lacquer_epoch_ms: int
    panel_thickness_mm: float | None
    arch_camber_mm: float | None
    cavity_volume_cc: float | None
    silk_strands: float | None
    twist_turns_per_m: float | None
    silk_tension_n: float | None
    humidity_rh_pct: float | None
    overtone_q_factor: float | None
    sustain_sec: float | None
    pickup_accel_g: float = 0.0
    wood_grade: str = "standard_paulownia"
    wood_age_years: int = 12
    panel_crack_flag: bool = False
    is_padding: bool = False
    target_relevance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MaskedCandidate:
    """Candidate annotated with slot/window mask status and canonical ordering key."""

    candidate: SoundboardCandidate
    canonical_key: tuple[str, int, str, str, int]
    active: bool
    mask_reason: str


@dataclass(frozen=True)
class IngestAuditStats:
    """Counters summarizing window clipping and slot masking during batch ingestion."""

    total_received: int
    active_count: int
    padding_masked: int
    empty_slot_masked: int
    window_too_early: int
    window_expired: int
    bench_counts: dict[str, int]


@dataclass(frozen=True)
class IngestedBatch:
    """Canonically ordered batch output with explicit active/masked partition."""

    craft_version: str
    window: LacquerWindowSpec | None
    all_records: tuple[MaskedCandidate, ...]
    active_records: tuple[MaskedCandidate, ...]
    stats: IngestAuditStats
