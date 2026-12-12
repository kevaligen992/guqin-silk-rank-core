"""Data contracts for physical integrity quarantine and heritage long-tail preservation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from guqin_silk_rank.tension_norm.contracts import NormalizedSilkVector


class WarpShieldError(ValueError):
    """Raised when cavity boundary rules are malformed or invalid."""


@dataclass(frozen=True)
class CavityPhysicalBounds:
    """Physical soundboard and silk-tension admissibility boundaries."""

    bounds_version: str
    thickness_min_mm: float
    thickness_max_mm: float
    camber_min_mm: float
    camber_max_mm: float
    cavity_min_cc: float
    cavity_max_cc: float
    tension_min_n: float
    tension_max_n: float
    humidity_min_pct: float
    humidity_max_pct: float
    overtone_q_min: float
    overtone_q_standard_upper: float
    overtone_q_heritage_upper: float
    min_heritage_wood_age: int
    heritage_wood_grades: tuple[str, ...]
    max_heritage_sustain_sec: float
    max_pickup_accel_g: float
    crack_quarantine_weight: Decimal
    mild_outlier_weight: Decimal

    @classmethod
    def default(cls) -> "CavityPhysicalBounds":
        """Construct default physical boundaries matching workshop standards."""
        return cls(
            bounds_version="cavity_2026_default",
            thickness_min_mm=6.5,
            thickness_max_mm=26.0,
            camber_min_mm=2.0,
            camber_max_mm=18.5,
            cavity_min_cc=1400.0,
            cavity_max_cc=5200.0,
            tension_min_n=12.0,
            tension_max_n=68.0,
            humidity_min_pct=20.0,
            humidity_max_pct=88.0,
            overtone_q_min=8.0,
            overtone_q_standard_upper=160.0,
            overtone_q_heritage_upper=420.0,
            min_heritage_wood_age=80,
            heritage_wood_grades=("century_cedar", "heritage_paulownia", "ancient_fir"),
            max_heritage_sustain_sec=18.0,
            max_pickup_accel_g=45.0,
            crack_quarantine_weight=Decimal("0"),
            mild_outlier_weight=Decimal("0.25"),
        )


@dataclass(frozen=True)
class ShieldedCandidate:
    """Normalized vector annotated with outlier weight, quarantine status, and heritage flag."""

    vector: NormalizedSilkVector
    sample_weight: Decimal
    quarantined: bool
    heritage_preserved: bool
    disposition: str
    reason: str


@dataclass(frozen=True)
class ShieldAuditSummary:
    """Breakdown of accepted, heritage-preserved, downweighted, and quarantined shards."""

    total_evaluated: int
    accepted_count: int
    heritage_preserved_count: int
    downweighted_count: int
    quarantined_count: int
    quarantined_by_reason: dict[str, int]


@dataclass(frozen=True)
class ShieldedBatch:
    """Complete output of warp shield adjudication for a craft batch."""

    bounds_version: str
    items: tuple[ShieldedCandidate, ...]
    summary: ShieldAuditSummary
