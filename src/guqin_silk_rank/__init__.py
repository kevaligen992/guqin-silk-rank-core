"""Guqin paulownia soundboard silk-string tension ranking engine."""

from .pipeline import (
    DEFAULT_CRAFT_VERSION,
    GuqinSilkPipeline,
    PipelineRunReport,
    build_synthetic_workshop_candidates,
    default_config_dir,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CRAFT_VERSION",
    "GuqinSilkPipeline",
    "PipelineRunReport",
    "__version__",
    "build_synthetic_workshop_candidates",
    "default_config_dir",
]
