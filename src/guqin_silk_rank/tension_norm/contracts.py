"""Data contracts for silk-string tension and soundboard acoustic normalization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

FEATURE_NAMES: tuple[str, ...] = (
    "panel_thickness_mm",
    "arch_camber_mm",
    "silk_strands",
    "twist_turns_per_m",
    "silk_tension_n",
    "humidity_rh_pct",
    "overtone_q_factor",
    "sustain_sec",
)

DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, -99999.0, 999999.0)


class TensionScaleError(ValueError):
    """Raised when feature scaling receives incompatible craft version or invalid inputs."""


@dataclass(frozen=True)
class FeatureColumnStat:
    """High-precision fitted location and dispersion parameters for one feature column."""

    name: str
    valid_count: int
    mean: Decimal
    std: Decimal
    zero_variance: bool
    extreme_compressed_count: int


@dataclass(frozen=True)
class ScalerCraftProfile:
    """Immutable versioned scaling profile locked to a craft revision."""

    craft_version: str
    feature_names: tuple[str, ...]
    stats: dict[str, FeatureColumnStat]
    sentinel_values: tuple[float, ...] = DEFAULT_SENTINELS
    extreme_upper_threshold: float = 1e18
    extreme_lower_threshold: float = 1e-18

    def zero_variance_columns(self) -> tuple[str, ...]:
        """Return feature names whose valid observations had zero dispersion."""
        return tuple(
            name for name in self.feature_names if self.stats[name].zero_variance
        )


@dataclass(frozen=True)
class NormalizedSilkVector:
    """Scaled feature vector with per-feature validity masks and provenance key."""

    canonical_key: tuple[str, int, str, str, int]
    instrument_id: str
    bench_id: str
    craft_version: str
    string_slot: int
    candidate_gauge_id: str
    lacquer_epoch_ms: int
    features: tuple[Decimal, ...]
    valid_mask: tuple[bool, ...]
    sentinel_count: int
    extreme_mapped_count: int
    target_relevance: float
    wood_grade: str
    wood_age_years: int
    panel_crack_flag: bool
    pickup_accel_g: float
    raw_tension_n: float | None
    raw_overtone_q: float | None
    raw_sustain_sec: float | None
    raw_panel_thickness_mm: float | None
    raw_arch_camber_mm: float | None
    raw_cavity_volume_cc: float | None
    raw_humidity_rh_pct: float | None

    def feature_as_floats(self) -> tuple[float, ...]:
        """Return float projection of scaled features for reporting and diagnostics."""
        return tuple(float(val) for val in self.features)
