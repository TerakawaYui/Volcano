"""Volcano V7: training-free detection and morphological validation of radio rings."""

from volcano.config import load_config, resolve_for_image
from volcano.detector import detect_window
from volcano.pipeline import run_archive, run_image
from volcano.scoring import evaluate_quality_tier, grade_candidate, rescore_catalog_rows

__version__ = "7.0.0"

__all__ = [
    "__version__",
    "detect_window",
    "evaluate_quality_tier",
    "grade_candidate",
    "load_config",
    "rescore_catalog_rows",
    "resolve_for_image",
    "run_archive",
    "run_image",
]
