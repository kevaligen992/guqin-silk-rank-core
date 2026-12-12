"""Physical boundary checking, crack/spike quarantine, and rare heritage wood preservation."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Iterable

from guqin_silk_rank.tension_norm.contracts import NormalizedSilkVector

from .contracts import (
    CavityPhysicalBounds,
    ShieldAuditSummary,
    ShieldedBatch,
    ShieldedCandidate,
    WarpShieldError,
)


def load_cavity_bounds(config_path: str | Path) -> CavityPhysicalBounds:
    """Load and validate soundboard physical bounds from JSON configuration."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    try:
        her, spk = raw["heritage_wood_rules"], raw["sensor_spike_limits"]
        bounds = CavityPhysicalBounds(
            bounds_version=str(raw["bounds_version"]),
            thickness_min_mm=float(raw["panel_thickness_mm"]["min"]),
            thickness_max_mm=float(raw["panel_thickness_mm"]["max"]),
            camber_min_mm=float(raw["arch_camber_mm"]["min"]),
            camber_max_mm=float(raw["arch_camber_mm"]["max"]),
            cavity_min_cc=float(raw["cavity_volume_cc"]["min"]),
            cavity_max_cc=float(raw["cavity_volume_cc"]["max"]),
            tension_min_n=float(raw["silk_tension_n"]["min"]),
            tension_max_n=float(raw["silk_tension_n"]["max"]),
            humidity_min_pct=float(raw["humidity_rh_pct"]["min"]),
            humidity_max_pct=float(raw["humidity_rh_pct"]["max"]),
            overtone_q_min=float(raw["overtone_q_factor"]["min"]),
            overtone_q_standard_upper=float(raw["overtone_q_factor"]["standard_upper"]),
            overtone_q_heritage_upper=float(raw["overtone_q_factor"]["heritage_upper"]),
            min_heritage_wood_age=int(her["min_wood_age_years"]),
            heritage_wood_grades=tuple(str(g) for g in her["qualified_grades"]),
            max_heritage_sustain_sec=float(her["max_sustain_sec"]),
            max_pickup_accel_g=float(spk["max_accel_g"]),
            crack_quarantine_weight=Decimal(str(spk["crack_quarantine_weight"])),
            mild_outlier_weight=Decimal(str(spk["mild_outlier_weight"])),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise WarpShieldError(f"Invalid cavity bounds configuration: {exc}") from exc
    if bounds.thickness_min_mm >= bounds.thickness_max_mm or bounds.tension_min_n >= bounds.tension_max_n:
        raise WarpShieldError("Physical min bound must be strictly less than max bound")
    if bounds.overtone_q_standard_upper > bounds.overtone_q_heritage_upper:
        raise WarpShieldError("overtone_q_factor standard_upper cannot exceed heritage_upper")
    return bounds


def _real(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value not in (-999.0, -9999.0, -99999.0, 999999.0)


class SoundboardWarpShield:
    """Adjudicate physical cracks, pickup spikes, and rare high-resonance cedar blanks."""

    def __init__(self, bounds: CavityPhysicalBounds | None = None) -> None:
        self._bounds = bounds or CavityPhysicalBounds.default()

    @property
    def bounds(self) -> CavityPhysicalBounds:
        return self._bounds

    def _is_heritage_wood(self, vec: NormalizedSilkVector) -> bool:
        return vec.wood_age_years >= self._bounds.min_heritage_wood_age and vec.wood_grade in self._bounds.heritage_wood_grades

    def _check_hard_violations(self, vec: NormalizedSilkVector) -> str | None:
        b = self._bounds
        if vec.panel_crack_flag:
            return "panel_split_crack"
        if not math.isfinite(vec.pickup_accel_g) or abs(vec.pickup_accel_g) > b.max_pickup_accel_g:
            return "pickup_sensor_spike"
        checks = (
            (vec.raw_panel_thickness_mm, b.thickness_min_mm, b.thickness_max_mm, "panel_thickness_out_of_bounds"),
            (vec.raw_arch_camber_mm, b.camber_min_mm, b.camber_max_mm, "arch_camber_out_of_bounds"),
            (vec.raw_cavity_volume_cc, b.cavity_min_cc, b.cavity_max_cc, "cavity_volume_out_of_bounds"),
            (vec.raw_tension_n, b.tension_min_n, b.tension_max_n, "silk_tension_out_of_bounds"),
            (vec.raw_humidity_rh_pct, b.humidity_min_pct, b.humidity_max_pct, "humidity_out_of_bounds"),
            (vec.raw_overtone_q, b.overtone_q_min, b.overtone_q_heritage_upper, "overtone_q_impossible"),
            (vec.raw_sustain_sec, 0.0, b.max_heritage_sustain_sec, "sustain_physically_impossible"),
        )
        for val, lo, hi, code in checks:
            if _real(val) and val is not None and (val < lo or val > hi):
                return code
        return None

    def evaluate_one(self, vec: NormalizedSilkVector) -> ShieldedCandidate:
        """Classify a single normalized vector into accepted, heritage, downweighted, or quarantined."""
        violation = self._check_hard_violations(vec)
        if violation is not None:
            return ShieldedCandidate(vec, self._bounds.crack_quarantine_weight, True, False, "quarantined", violation)

        is_heritage = self._is_heritage_wood(vec)
        high_q = _real(vec.raw_overtone_q) and vec.raw_overtone_q is not None and vec.raw_overtone_q > self._bounds.overtone_q_standard_upper
        long_sus = _real(vec.raw_sustain_sec) and vec.raw_sustain_sec is not None and vec.raw_sustain_sec > 9.5

        if high_q or long_sus:
            if is_heritage:
                return ShieldedCandidate(vec, Decimal("1"), False, True, "heritage_preserved", "century_wood_high_resonance_long_tail")
            return ShieldedCandidate(vec, self._bounds.mild_outlier_weight, False, False, "downweighted_outlier", "unverified_high_resonance_tail")
        if vec.sentinel_count >= 4:
            return ShieldedCandidate(vec, self._bounds.mild_outlier_weight, False, False, "downweighted_outlier", "sparse_acoustic_telemetry")
        return ShieldedCandidate(vec, Decimal("1"), False, is_heritage, "accepted", "heritage_verified" if is_heritage else "healthy_soundboard")

    def adjudicate(self, vectors: Iterable[NormalizedSilkVector]) -> ShieldedBatch:
        """Evaluate all vectors in canonical key order and return audit summary."""
        shielded = tuple(self.evaluate_one(v) for v in sorted(vectors, key=lambda v: v.canonical_key))
        accepted = heritage_cnt = downweighted = quarantined = 0
        q_reasons: dict[str, int] = {}
        for item in shielded:
            if item.quarantined:
                quarantined += 1
                q_reasons[item.reason] = q_reasons.get(item.reason, 0) + 1
            elif item.disposition == "heritage_preserved":
                heritage_cnt += 1
            elif item.disposition == "downweighted_outlier":
                downweighted += 1
            else:
                accepted += 1
                heritage_cnt += int(item.heritage_preserved)
        summary = ShieldAuditSummary(len(shielded), accepted, heritage_cnt, downweighted, quarantined, dict(sorted(q_reasons.items())))
        return ShieldedBatch(self._bounds.bounds_version, shielded, summary)
