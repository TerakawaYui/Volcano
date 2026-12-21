"""Selection contract, including the previously contradictory cases."""
from copy import deepcopy

import numpy as np
import pytest

from volcano.config import load_config, validate_config
from volcano.dedup import deduplicate_candidates
from volcano.scoring import grade_candidate, priority
from volcano.validation import cavity_profile


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def fit():
    return dict(
        envelope_supported=True, wall_center_safe=True, effective_arc_beams=6.,
        shell_snr=10., flat_advantage_legacy=-.1, clump_advantage=-.2,
        wall_fraction=.85, wall_inner_drop=2., wall_outer_drop=2.,
        wall_peak=6., wall_run_beams=6., wall_sagitta_beams=.5, wall_retention=.8,
        wall_context_contrast=5., original_wall_fraction=.8, original_wall_inner_drop=2.,
        precision_cv_disk_gain=.15, precision_cv_blob_gain=.08,
        original_weak_arc_fraction=.78, original_contrast_ratio=.28, original_roughness=.15,
        original_visible_fraction=.6, original_arc_fraction=.3, relative_depth=.2,
    )


@pytest.mark.parametrize("change", [
    {"original_wall_fraction": .478}, {"original_wall_fraction": .544},
    {"precision_cv_blob_gain": None}, {"precision_cv_disk_gain": float("nan")},
    {"precision_control_error": "insufficient_fold_pixels"},
    {"precision_cv_disk_gain": -.11}, {"precision_cv_blob_gain": -1.1},
    {"precision_cv_blob_gain": -.4, "original_roughness": .32},
    {"precision_cv_blob_gain": -.4, "original_weak_arc_fraction": .5},
    {"wall_context_contrast": 3.9}, {"shell_snr": 7.5},
])
def test_no_visual_override(fit, cfg, change):
    fit.update(tier="result", quality_tier="clear", visual_class="clear",
               admission="morphology_only", detection_passed=True)
    output = grade_candidate(fit | change, cfg)
    assert output["tier"] == "unconfirmed_result"
    assert not output["detection_passed"] and not output["visual_class"]
    assert output["visual_score"] is None


@pytest.mark.parametrize("field", ["original_visible_fraction", "original_arc_fraction",
                                   "relative_depth"])
def test_labels_cannot_change_membership(fit, cfg, field):
    admitted = grade_candidate(fit, cfg)
    assert admitted["visual_class"] == "clear"
    lower = grade_candidate(fit | {field: None}, cfg)
    assert lower["tier"] == "result" and lower["visual_class"] == "tentative"
    assert priority(fit | admitted) == priority(fit | lower)


def test_threshold_equality_and_disputed_model(fit, cfg):
    fit.update(original_wall_fraction=.65, original_visible_fraction=.45,
               original_arc_fraction=.25, relative_depth=.08,
               precision_cv_blob_gain=.02)
    result = grade_candidate(fit, cfg)
    assert result["visual_class"] == "clear" and result["cv_preferred"]
    disputed = grade_candidate(fit | {"precision_cv_blob_gain": -.52}, cfg)
    assert disputed["detection_passed"] and disputed["cv_status"] == "contested"
    assert not disputed["cv_preferred"]


def test_closed_wall_needs_valid_cv(fit, cfg):
    fit.update(original_wall_fraction=1., shell_snr=6.86)
    assert grade_candidate(fit, cfg)["detection_passed"]
    fit.pop("precision_cv_disk_gain")
    assert not grade_candidate(fit, cfg)["detection_passed"]


def test_lazy_validation(fit, cfg):
    def unexpected():
        pytest.fail("unnecessary cross validation")
    assert grade_candidate(fit | {"wall_fraction": .5}, cfg, validate=unexpected)["tier"] == "unconfirmed_result"
    assert grade_candidate(fit | {"shell_snr": .1}, cfg, validate=unexpected)["tier"] == "excluded"


def test_small_aperture():
    field = np.ones((21, 21))
    field[10, 10:12] = 0.
    fit = dict(x=10.5, y=10., r=3., e1=0., e2=0., _origin=(0, 0))
    result = cavity_profile(field, fit)
    assert result["central_pixels"] == 2 and result["original_cavity_depth"] == 1.
    assert result["depth_method"] == "interpolated_center"
    field[10, 10:12] = np.nan
    assert cavity_profile(field, fit)["original_cavity_depth"] is None


def test_rim_dedup_is_deterministic_and_direct(fit, cfg):
    fit.update(grade_candidate(fit, cfg))
    fit.update(fitted_center_x=0., fitted_center_y=0., r=5.)
    a = fit | dict(rank=1)
    b = fit | dict(rank=2, fitted_center_x=3.)
    c = fit | dict(rank=3, fitted_center_x=6.)
    points = {i: np.arange(12).reshape(-1, 2) for i in (1, 2, 3)}
    for rows in ([a, b, c], [c, b, a]):
        kept, removed = deduplicate_candidates(rows, 3., points)
        assert [r["rank"] for r in kept] == [1, 3]
        assert removed[2]["duplicate_of_rank"] == 1
        assert removed[2]["match"] == "rim"


def test_invalid_thresholds(cfg):
    for section, key, invalid in (("morphology", "arc", 1.01),
                                  ("scoring", "disk_floor", .1),
                                  ("contested", "roughness", float("nan"))):
        bad = deepcopy(cfg)
        bad[section][key] = invalid
        with pytest.raises(ValueError):
            validate_config(bad)



def test_no_stale_gain_reuse(fit, cfg):
    output = grade_candidate(fit, cfg, validate=lambda: {"precision_cv_disk_gain": .8})
    assert not output["detection_passed"]
    assert output["cv_status"] == "unavailable"


def test_visual_configuration_cannot_change_detection(fit, cfg):
    decision = grade_candidate(fit, cfg)
    cfg["morphology"].update(coverage=.99, arc=.99, depth=.99)
    other = grade_candidate(fit, cfg)
    assert decision["visual_class"] != other["visual_class"]
    for key in ("tier", "detection_passed", "reason", "cv_status", "cv_preferred"):
        assert decision[key] == other[key]
