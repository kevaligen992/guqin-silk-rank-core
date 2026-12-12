"""Paulownia soundboard and silk-string candidate batch ingestion package."""

from .contracts import (
    CANONICAL_SLOTS, IngestAuditStats, IngestedBatch, LacquerWindowSpec,
    MaskedCandidate, SoundboardCandidate, StringGaugeEntry, WorkshopPayloadError,
)
from .service import (
    PaulowniaIngestService, canonical_candidate_key, load_gauge_catalog, parse_candidate_record,
)

__all__ = [
    "CANONICAL_SLOTS", "IngestAuditStats", "IngestedBatch", "LacquerWindowSpec",
    "MaskedCandidate", "PaulowniaIngestService", "SoundboardCandidate",
    "StringGaugeEntry", "WorkshopPayloadError", "canonical_candidate_key",
    "load_gauge_catalog", "parse_candidate_record",
]
