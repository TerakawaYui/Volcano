"""Volcano V8: training-free detection and morphological validation of radio rings."""

from volcano.config import load_config, resolve_for_image
from volcano.detector import detect_window
from volcano.pipeline import run_archive, run_image
from volcano.scoring import detect, classify, grade_candidate

__version__ = "8.0.0"

__all__ = [
    "__version__",
    "detect_window",
    "detect",
    "grade_candidate",
    "load_config",
    "classify",
    "resolve_for_image",
    "run_archive",
    "run_image",
]
