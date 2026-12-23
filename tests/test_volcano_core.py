"""Core unit tests for Volcano (config, statistical selection, single-FITS dedup, eCDF grading)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "Grading"))

from grade_ecdf import compute_ecdf_scores, extract_matrix  # noqa: E402
from volcano.config import load_config  # noqa: E402
from volcano.dedup import deduplicate_candidates  # noqa: E402
from volcano.scoring import detect  # noqa: E402


def test_default_config_valid() -> None:
    cfg = load_config()
    for section in ("envelopes", "detection", "modulated_ring", "wall", "scoring", "contested", "dedup"):
        assert section in cfg


def test_single_fits_dedup_similar_scale_and_priority() -> None:
    beam = 4.0
    base = dict(
        tier="result",
        cv_preferred=True,
        precision_cv_disk_gain=0.20,
        precision_cv_blob_gain=0.20,
        original_wall_fraction=0.80,
        shell_snr=15.0,
        e1=0.0,
        e2=0.0,
        width=2.0,
    )
    rows = [
        dict(base, rank=1, fitted_center_x=100.0, fitted_center_y=100.0, r=10.0),
        dict(base, rank=2, fitted_center_x=102.0, fitted_center_y=100.0, r=10.5, precision_cv_disk_gain=0.35, precision_cv_blob_gain=0.35),
        dict(base, rank=3, fitted_center_x=100.5, fitted_center_y=100.0, r=18.0),  # different scale: keep
        dict(base, rank=4, fitted_center_x=100.1, fitted_center_y=100.0, r=10.1, cv_preferred=False),  # contested: lose
    ]
    pts = {r["rank"]: np.array([[r["fitted_center_x"] + r["r"], r["fitted_center_y"]]]) for r in rows}
    kept, dups = deduplicate_candidates(rows, beam, pts, dict(min_conv_cos=0.45, min_radius_ratio=0.70))
    assert sorted(r["rank"] for r in kept) == [2, 3]
    assert dups[1]["duplicate_of_rank"] == 2
    assert dups[4]["duplicate_of_rank"] == 2


def test_detect_tiers() -> None:
    cfg = load_config()
    good = dict(
        envelope_supported=True,
        original_wall_veto=False,
        wall_center_safe=True,
        wall_fraction=0.85,
        wall_run_beams=6.0,
        wall_peak=5.0,
        wall_inner_drop=3.0,
        wall_outer_drop=3.0,
        wall_retention=0.95,
        wall_sagitta_beams=0.5,
        wall_context_contrast=7.0,
        shell_snr=18.0,
        effective_arc_beams=6.0,
        original_wall_fraction=0.85,
        original_wall_inner_drop=3.0,
        flat_advantage_legacy=-0.1,
        clump_advantage=-0.1,
        precision_cv_disk_gain=0.25,
        precision_cv_blob_gain=0.25,
    )
    res = detect(good, cfg)
    assert res["tier"] == "result" and res["cv_status"] == "preferred"

    bad_cv = dict(good, precision_cv_disk_gain=-0.25)
    res_bad = detect(bad_cv, cfg)
    assert res_bad["tier"] == "unconfirmed_result" and res_bad["detection_passed"] is False


def test_ecdf_grading_monotonicity() -> None:
    sample = [
        dict(original_roughness=0.30, original_weak_arc_beams=3.5, original_wall_fraction=0.66, q=0.60, full_circle_snr=8.0, relative_depth=0.05),
        dict(original_roughness=0.15, original_weak_arc_beams=7.0, original_wall_fraction=0.82, q=0.80, full_circle_snr=20.0, relative_depth=0.25),
        dict(original_roughness=0.06, original_weak_arc_beams=12.0, original_wall_fraction=0.98, q=0.96, full_circle_snr=80.0, relative_depth=0.50),
    ]
    X = extract_matrix(sample)
    q_pct, _ = compute_ecdf_scores(X, X)
    assert 0.0 <= q_pct[0] < q_pct[1] < q_pct[2] <= 100.0
