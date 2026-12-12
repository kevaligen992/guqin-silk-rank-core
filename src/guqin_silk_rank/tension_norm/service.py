"""Robust versioned feature scaling with sentinel isolation and extreme-scale mapping."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from guqin_silk_rank.paulownia_in.contracts import MaskedCandidate, SoundboardCandidate

from .contracts import (
    DEFAULT_SENTINELS,
    FEATURE_NAMES,
    FeatureColumnStat,
    NormalizedSilkVector,
    ScalerCraftProfile,
    TensionScaleError,
)

_HIGH_PREC = 50
_ZERO_VAR_FLOOR = Decimal("1e-30")
_Z_CLIP_BOUND = Decimal("12")


def is_missing_sentinel(
    value: float | None,
    sentinel_values: Sequence[float] = DEFAULT_SENTINELS,
) -> bool:
    """Detect None, NaN, Inf, or configured workshop sentinel placeholders."""
    if value is None or not math.isfinite(value):
        return True
    return any(math.isclose(value, s, rel_tol=0.0, abs_tol=1e-9) for s in sentinel_values)


def stabilize_extreme_scalar(
    value: float,
    upper_threshold: float = 1e18,
    lower_threshold: float = 1e-18,
) -> tuple[Decimal, bool]:
    """Map extreme magnitudes (e.g. 1e120 / 1e-120) smoothly without overflow or collapse."""
    if value == 0.0:
        return Decimal("0"), False
    abs_val = abs(value)
    sign = Decimal("1") if value > 0.0 else Decimal("-1")
    with localcontext() as ctx:
        ctx.prec = _HIGH_PREC
        if abs_val >= upper_threshold:
            excess = Decimal(str(math.log10(abs_val / upper_threshold)))
            anchor = Decimal(str(math.log10(upper_threshold)))
            return sign * (anchor + Decimal("1") + excess), True
        if abs_val <= lower_threshold:
            ratio = Decimal(str(math.log10(abs_val / lower_threshold)))
            scale = Decimal("1") / (Decimal("1") + abs(ratio))
            return sign * scale * Decimal("1e-6"), True
        return Decimal(repr(value)), False


def extract_raw_feature_map(cand: SoundboardCandidate) -> dict[str, float | None]:
    """Extract ordered acoustic and silk-string features from a SoundboardCandidate."""
    return {
        "panel_thickness_mm": cand.panel_thickness_mm,
        "arch_camber_mm": cand.arch_camber_mm,
        "silk_strands": cand.silk_strands,
        "twist_turns_per_m": cand.twist_turns_per_m,
        "silk_tension_n": cand.silk_tension_n,
        "humidity_rh_pct": cand.humidity_rh_pct,
        "overtone_q_factor": cand.overtone_q_factor,
        "sustain_sec": cand.sustain_sec,
    }


def _shifted_mean_and_std(values: Sequence[Decimal]) -> tuple[Decimal, Decimal]:
    """Compute exact shifted mean and population std in 50-digit Decimal arithmetic."""
    count = len(values)
    if count == 0:
        return Decimal("0"), Decimal("0")
    with localcontext() as ctx:
        ctx.prec = _HIGH_PREC
        anchor, n_dec = values[0], Decimal(count)
        sum_d = Decimal("0")
        sum_sq = Decimal("0")
        for val in values:
            diff = val - anchor
            sum_d += diff
            sum_sq += diff * diff
        mean = anchor + sum_d / n_dec
        var = (sum_sq - (sum_d * sum_d) / n_dec) / n_dec
        return (mean, var.sqrt()) if var > Decimal("0") else (mean, Decimal("0"))


class TensionFeatureScaler:
    """Craft-version-locked feature scaler isolating sentinels and extreme magnitudes."""

    def __init__(
        self,
        sentinel_values: tuple[float, ...] = DEFAULT_SENTINELS,
        extreme_upper_threshold: float = 1e18,
        extreme_lower_threshold: float = 1e-18,
    ) -> None:
        self._sentinels = sentinel_values
        self._upper = extreme_upper_threshold
        self._lower = extreme_lower_threshold

    def fit(self, records: Iterable[MaskedCandidate], craft_version: str) -> ScalerCraftProfile:
        """Fit deterministic feature statistics strictly over active, non-sentinel entries."""
        active = sorted((r for r in records if r.active), key=lambda r: r.canonical_key)
        col_values: dict[str, list[Decimal]] = {name: [] for name in FEATURE_NAMES}
        extreme_cnts: dict[str, int] = {name: 0 for name in FEATURE_NAMES}

        for rec in active:
            if rec.candidate.craft_version != craft_version:
                raise TensionScaleError(f"Record craft '{rec.candidate.craft_version}' != '{craft_version}'")
            raw_map = extract_raw_feature_map(rec.candidate)
            for name in FEATURE_NAMES:
                raw_val = raw_map[name]
                if is_missing_sentinel(raw_val, self._sentinels):
                    continue
                assert raw_val is not None
                mapped, is_ext = stabilize_extreme_scalar(raw_val, self._upper, self._lower)
                col_values[name].append(mapped)
                extreme_cnts[name] += int(is_ext)

        stats: dict[str, FeatureColumnStat] = {}
        for name in FEATURE_NAMES:
            vals = col_values[name]
            mean, std = _shifted_mean_and_std(vals)
            zero_var = len(vals) <= 1 or std <= _ZERO_VAR_FLOOR
            stats[name] = FeatureColumnStat(
                name, len(vals), mean, Decimal("0") if zero_var else std, zero_var, extreme_cnts[name]
            )
        return ScalerCraftProfile(craft_version, FEATURE_NAMES, stats, self._sentinels, self._upper, self._lower)

    def transform(
        self,
        records: Iterable[MaskedCandidate],
        profile: ScalerCraftProfile,
    ) -> tuple[NormalizedSilkVector, ...]:
        """Transform active records using a locked craft profile with zero-variance protection."""
        active = sorted((r for r in records if r.active), key=lambda r: r.canonical_key)
        vectors: list[NormalizedSilkVector] = []
        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            for rec in active:
                c = rec.candidate
                if c.craft_version != profile.craft_version:
                    raise TensionScaleError(f"Craft mismatch: '{c.craft_version}' vs '{profile.craft_version}'")
                raw_map = extract_raw_feature_map(c)
                scaled: list[Decimal] = []
                mask: list[bool] = []
                s_hits = ext_hits = 0
                for name in profile.feature_names:
                    rv = raw_map[name]
                    if is_missing_sentinel(rv, profile.sentinel_values):
                        scaled.append(Decimal("0"))
                        mask.append(False)
                        s_hits += 1
                        continue
                    assert rv is not None
                    mapped, is_ext = stabilize_extreme_scalar(rv, profile.extreme_upper_threshold, profile.extreme_lower_threshold)
                    ext_hits += int(is_ext)
                    st = profile.stats[name]
                    if st.zero_variance or st.std <= _ZERO_VAR_FLOOR:
                        z_val = Decimal("0")
                    else:
                        z_val = max(-_Z_CLIP_BOUND, min(_Z_CLIP_BOUND, (mapped - st.mean) / st.std))
                    scaled.append(z_val)
                    mask.append(True)
                vectors.append(
                    NormalizedSilkVector(
                        rec.canonical_key, c.instrument_id, c.bench_id, c.craft_version,
                        c.string_slot, c.candidate_gauge_id, c.lacquer_epoch_ms,
                        tuple(scaled), tuple(mask), s_hits, ext_hits, c.target_relevance,
                        c.wood_grade, c.wood_age_years, c.panel_crack_flag, c.pickup_accel_g,
                        c.silk_tension_n, c.overtone_q_factor, c.sustain_sec,
                        c.panel_thickness_mm, c.arch_camber_mm, c.cavity_volume_cc, c.humidity_rh_pct,
                    )
                )
        return tuple(vectors)
