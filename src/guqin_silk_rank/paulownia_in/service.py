"""Ingestion, lacquer-window boundary clipping, slot masking, and micro-batch slicing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from .contracts import (
    CANONICAL_SLOTS,
    IngestAuditStats,
    IngestedBatch,
    LacquerWindowSpec,
    MaskedCandidate,
    SoundboardCandidate,
    StringGaugeEntry,
    WorkshopPayloadError,
)


def canonical_candidate_key(item: SoundboardCandidate) -> tuple[str, int, str, str, int]:
    """Build deterministic canonical ordering key independent of arrival order."""
    return (
        item.instrument_id.strip(),
        int(item.string_slot),
        item.candidate_gauge_id.strip(),
        item.bench_id.strip(),
        int(item.lacquer_epoch_ms),
    )


def _opt_float(raw: Any, field_name: str) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise WorkshopPayloadError(f"Field '{field_name}' cannot be boolean")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise WorkshopPayloadError(f"Field '{field_name}' must be numeric, got {raw!r}") from exc


def _req_str(payload: dict[str, Any], name: str, allow_empty: bool = False) -> str:
    if name not in payload or not isinstance(payload[name], str):
        raise WorkshopPayloadError(f"Field '{name}' must be a string")
    val = payload[name].strip()
    if not allow_empty and not val:
        raise WorkshopPayloadError(f"Field '{name}' must not be empty")
    return val


def _req_int(payload: dict[str, Any], name: str) -> int:
    val = payload.get(name)
    if isinstance(val, bool) or not isinstance(val, int):
        raise WorkshopPayloadError(f"Field '{name}' must be an integer")
    return val


def parse_candidate_record(payload: dict[str, Any]) -> SoundboardCandidate:
    """Validate and convert a JSON dictionary into a SoundboardCandidate contract."""
    if not isinstance(payload, dict):
        raise WorkshopPayloadError("Candidate record must be a JSON object")
    is_pad = bool(payload.get("is_padding", False))
    wood_age = payload.get("wood_age_years", 12)
    if isinstance(wood_age, bool) or not isinstance(wood_age, int) or wood_age < 0:
        raise WorkshopPayloadError("Field 'wood_age_years' must be a non-negative integer")
    extra = payload.get("metadata", {})
    if not isinstance(extra, dict):
        raise WorkshopPayloadError("Field 'metadata' must be a dictionary")
    accel = _opt_float(payload.get("pickup_accel_g", 0.0), "pickup_accel_g")
    rel = _opt_float(payload.get("target_relevance", 0.0), "target_relevance")
    return SoundboardCandidate(
        instrument_id=_req_str(payload, "instrument_id", allow_empty=is_pad),
        bench_id=_req_str(payload, "bench_id", allow_empty=is_pad),
        craft_version=_req_str(payload, "craft_version"),
        string_slot=_req_int(payload, "string_slot"),
        candidate_gauge_id=_req_str(payload, "candidate_gauge_id", allow_empty=True),
        lacquer_epoch_ms=_req_int(payload, "lacquer_epoch_ms"),
        panel_thickness_mm=_opt_float(payload.get("panel_thickness_mm"), "panel_thickness_mm"),
        arch_camber_mm=_opt_float(payload.get("arch_camber_mm"), "arch_camber_mm"),
        cavity_volume_cc=_opt_float(payload.get("cavity_volume_cc"), "cavity_volume_cc"),
        silk_strands=_opt_float(payload.get("silk_strands"), "silk_strands"),
        twist_turns_per_m=_opt_float(payload.get("twist_turns_per_m"), "twist_turns_per_m"),
        silk_tension_n=_opt_float(payload.get("silk_tension_n"), "silk_tension_n"),
        humidity_rh_pct=_opt_float(payload.get("humidity_rh_pct"), "humidity_rh_pct"),
        overtone_q_factor=_opt_float(payload.get("overtone_q_factor"), "overtone_q_factor"),
        sustain_sec=_opt_float(payload.get("sustain_sec"), "sustain_sec"),
        pickup_accel_g=0.0 if accel is None else accel,
        wood_grade=str(payload.get("wood_grade", "standard_paulownia")).strip() or "standard_paulownia",
        wood_age_years=wood_age,
        panel_crack_flag=bool(payload.get("panel_crack_flag", False)),
        is_padding=is_pad,
        target_relevance=0.0 if rel is None else rel,
        metadata=dict(extra),
    )


def load_gauge_catalog(config_path: str | Path) -> dict[str, StringGaugeEntry]:
    """Load standard workshop silk-string gauge definitions from JSON configuration."""
    gauges = json.loads(Path(config_path).read_text(encoding="utf-8")).get("gauges")
    if not isinstance(gauges, list) or not gauges:
        raise WorkshopPayloadError("Gauge catalog config must define non-empty 'gauges' list")
    return {
        str(e["gauge_id"]).strip(): StringGaugeEntry(
            gauge_id=str(e["gauge_id"]).strip(),
            string_slot=int(e["string_slot"]),
            silk_strands=int(e["silk_strands"]),
            twist_turns_per_m=float(e["twist_turns_per_m"]),
            nominal_tension_n=float(e["nominal_tension_n"]),
            diameter_mm=float(e["diameter_mm"]),
            glue_ratio=float(e["glue_ratio"]),
        )
        for e in gauges
    }


class PaulowniaIngestService:
    """Canonical batch ingester enforcing lacquer window boundaries and slot masking."""

    def __init__(self, known_gauges: dict[str, StringGaugeEntry] | None = None) -> None:
        self._known_gauges = dict(known_gauges or {})

    @property
    def known_gauges(self) -> dict[str, StringGaugeEntry]:
        return dict(self._known_gauges)

    def ingest(
        self,
        candidates: Iterable[SoundboardCandidate],
        window: LacquerWindowSpec | None = None,
        expected_craft_version: str | None = None,
    ) -> IngestedBatch:
        """Mask padding/empty slots, apply [start, end) window clipping, and canonically sort."""
        items = list(candidates)
        if not items:
            stats = IngestAuditStats(0, 0, 0, 0, 0, 0, {})
            return IngestedBatch(expected_craft_version or "unassigned", window, (), (), stats)

        versions = {c.craft_version for c in items if not c.is_padding}
        if expected_craft_version is not None:
            bad = sorted(v for v in versions if v != expected_craft_version)
            if bad:
                raise WorkshopPayloadError(f"Batch craft_version {bad} != '{expected_craft_version}'")
            craft_version = expected_craft_version
        elif len(versions) > 1:
            raise WorkshopPayloadError(f"Mixed craft versions in batch: {sorted(versions)}")
        else:
            craft_version = next(iter(versions), items[0].craft_version)

        pad_cnt = empty_cnt = early_cnt = exp_cnt = 0
        bench_counts: dict[str, int] = {}
        annotated: list[MaskedCandidate] = []
        for item in items:
            key = canonical_candidate_key(item)
            if item.is_padding:
                pad_cnt += 1
                annotated.append(MaskedCandidate(item, key, False, "padding_slot"))
            elif item.string_slot not in CANONICAL_SLOTS or not item.candidate_gauge_id.strip():
                empty_cnt += 1
                annotated.append(MaskedCandidate(item, key, False, "empty_string_slot"))
            elif window is not None and window.classify_epoch(item.lacquer_epoch_ms) != "accepted":
                verdict = window.classify_epoch(item.lacquer_epoch_ms)
                early_cnt += int(verdict == "too_early")
                exp_cnt += int(verdict == "window_expired")
                annotated.append(MaskedCandidate(item, key, False, f"window_{verdict}" if verdict == "too_early" else verdict))
            else:
                bench_counts[item.bench_id] = bench_counts.get(item.bench_id, 0) + 1
                annotated.append(MaskedCandidate(item, key, True, "active"))

        annotated.sort(key=lambda r: (r.canonical_key, 0 if r.active else 1, r.mask_reason))
        active = tuple(r for r in annotated if r.active)
        stats = IngestAuditStats(
            len(annotated), len(active), pad_cnt, empty_cnt, early_cnt, exp_cnt, dict(sorted(bench_counts.items()))
        )
        return IngestedBatch(craft_version, window, tuple(annotated), active, stats)

    def slice_micro_batches(self, records: Sequence[MaskedCandidate], batch_size: int) -> list[tuple[MaskedCandidate, ...]]:
        """Partition canonical active records into fixed-size micro-batches."""
        if batch_size <= 0:
            raise WorkshopPayloadError("batch_size must be a positive integer")
        active = [r for r in records if r.active]
        return [tuple(active[i : i + batch_size]) for i in range(0, len(active), batch_size)]

    def partition_by_bench(self, records: Sequence[MaskedCandidate]) -> dict[str, tuple[MaskedCandidate, ...]]:
        """Group active records by workshop bench_id in deterministic key order."""
        grouped: dict[str, list[MaskedCandidate]] = {}
        for rec in records:
            if rec.active:
                grouped.setdefault(rec.candidate.bench_id, []).append(rec)
        return {bid: tuple(sorted(v, key=lambda r: r.canonical_key)) for bid, v in sorted(grouped.items())}
