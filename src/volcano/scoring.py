"""Acceptance gates, dimensionless quality grading, and catalog re-scoring.

Detection and morphology have separate decisions. Catalog replay can reuse
saved measurements and fold losses, but cannot recover missing fits or folds.
"""

from __future__ import annotations

import numpy as np


def _is_finite(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(
        np.isfinite(value)
    )


def evaluate_baseline_gate(row: dict, cfg: dict) -> dict:
    """Evaluate baseline weak/high wall and in-sample competitor gates."""
    scoring = cfg["scoring"]
    wall_cfg = cfg["wall"]

    required_keys = (
        "shell_snr",
        "effective_arc_beams",
        "flat_advantage",
        "clump_advantage",
        "background_center_shift",
        "flat_advantage_legacy",
        "wall_context_scatter",
    )
    if not all(_is_finite(row.get(k)) for k in required_keys):
        return dict(tier="excluded", reason="invalid_measurement")
    if not row.get("envelope_supported", False):
        return dict(tier="excluded", reason="no_bright_envelope")
    if row.get("original_wall_veto", False):
        return dict(tier="excluded", reason="no_original_wall")

    for key, minimum in wall_cfg["weak"].items():
        value = row.get("wall_" + key)
        if not _is_finite(value):
            return dict(tier="excluded", reason="invalid_observed_wall")
        if value < minimum:
            return dict(tier="excluded", reason="wall_" + key)

    for key, limit, is_min in (
        ("effective_arc_beams", scoring["weak_arc_beams"], True),
        ("flat_advantage_legacy", scoring["weak_flat_max"], False),
        ("clump_advantage", scoring["weak_clump_max"], False),
        ("shell_snr", scoring["weak_snr"], True),
    ):
        if row[key] < limit if is_min else row[key] > limit:
            return dict(tier="excluded", reason=key)

    shift = float(
        row["background_center_shift"] / max(1.0, row["wall_context_scatter"])
    )
    original_ok = all(
        _is_finite(row.get("original_wall_" + key))
        and row["original_wall_" + key] >= wall_cfg["high"][key]
        for key in ("fraction", "inner_drop", "outer_drop")
    )

    strong = (
        original_ok
        and row["shell_snr"] >= scoring["high_snr"]
        and row["effective_arc_beams"] >= scoring["high_arc_beams"]
        and row["flat_advantage"] <= scoring["high_flat_max"]
        and row["clump_advantage"] <= scoring["high_clump_max"]
        and abs(shift) <= scoring["high_background_shift_max"]
        and all(
            row["wall_" + key] >= minimum for key, minimum in wall_cfg["high"].items()
        )
    )
    return dict(
        tier="result" if strong else "unconfirmed_result",
        reason=(
            "observed_wall_and_joint_evidence" if strong else "requires_visual_review"
        ),
        background_context_shift=shift,
        original_high_wall_pass=bool(original_ok),
    )


def check_cv_prerequisites(row: dict, cfg: dict) -> list[str]:
    """Check high-tier SNR and unsubtracted wall prerequisites before running CV."""
    scoring = cfg["scoring"]
    wall_high = cfg["wall"]["high"]
    failures: list[str] = []

    if not row.get("wall_center_safe", False):
        failures.append("wall_geometry_not_remeasured")

    def require_min(key: str, threshold: float) -> None:
        actual = row.get(key)
        if not _is_finite(actual) or actual < threshold:
            failures.append(key)

    require_min("shell_snr", scoring["high_snr"])
    for key in ("fraction", "peak", "context_contrast"):
        require_min("wall_" + key, wall_high[key])
    require_min("original_wall_fraction", wall_high["fraction"])
    return failures


def _legacy_quality_tier(row: dict, cfg: dict) -> tuple[str, list[str]]:
    """Assign dimensionless morphological quality tiers (gold, silver, borderline).

    To experiment with a custom continuous score or updated threshold boundaries,
    edit the thresholds in ``configs/default.json`` under ``scoring`` or extend
    this function directly.
    """
    sc = cfg["scoring"]
    r_beams = row.get("radius_beams")
    if r_beams is None and row.get("beam_fwhm_px"):
        r_beams = float(row["r"]) / float(row["beam_fwhm_px"])

    blob_g = float(row.get("precision_cv_blob_gain", 0.0))
    cav = float(row.get("original_cavity_depth", 0.0))
    in_drop = float(row.get("original_wall_inner_drop", 0.0))
    part = float(row.get("angular_participation", 72.0))
    src_cnt = int(row.get("source_count", 0))
    snr = float(row.get("shell_snr", 0.0))
    mode = row.get("support_mode", "full")

    min_r_bm = float(sc["gold_min_radius_beams"])
    min_snr = float(sc["gold_min_snr"])
    min_blob = float(sc["gold_min_blob_gain"])
    cav_ov = float(sc["gold_cavity_override"])
    drop_ov = float(sc["gold_inner_drop_override"])
    arc_part = float(sc["gold_arc_min_participation"])

    flags: list[str] = []
    if (
        r_beams is not None
        and r_beams < min_r_bm
        and blob_g < float(sc["borderline_subbeam_blob_gain"])
    ):
        flags.append("subbeam_low_blob_gain")
    if (
        mode == "arc"
        and part < float(sc["borderline_sparse_arc_participation"])
        and src_cnt >= 1
    ):
        flags.append("sparse_arc_crowded")
    if (
        mode == "arc"
        and snr < float(sc["borderline_low_snr_arc"])
        and blob_g < min_blob
    ):
        flags.append("low_snr_arc_blob_ambiguity")

    if flags:
        return "borderline", flags

    is_gold = (
        (r_beams is None or r_beams >= min_r_bm)
        and snr >= min_snr
        and (mode == "full" or part >= arc_part)
        and (blob_g >= min_blob or (cav >= cav_ov and in_drop >= drop_ov))
    )
    return ("gold" if is_gold else "silver"), []


def _visibility(row: dict, limits: dict, *, weight_brightness: bool = True) -> float:
    """Pre-PSF visibility, optionally without the median brightness penalty."""
    bright = row["original_arc_fraction"]
    # Credit only the excess length of the longest weak run. The two runs
    # need not be co-located, so this is a length comparison, not a union.
    extra = max(0.0, row["original_weak_arc_fraction"] - bright)
    arc = bright + limits.get("weak_arc_weight", 0.0) * extra
    continuity = (arc + row["original_visible_fraction"]) / 2
    resolution = np.clip(row["radius_beams"], 0, 3)
    brightness = np.clip(row["original_mid_snr"] / 8, 0, 1) if weight_brightness else 1
    prominence = np.clip(row["original_high_ratio"], 0, 1)
    return float(
        continuity * np.sqrt(resolution * brightness) * prominence
        / (0.1 + row["original_roughness"])
    )


def _morphology(row: dict, cfg: dict) -> tuple[str, list[str]]:
    """Rate visible structure independently of the statistical detection gates."""
    limits = cfg["morphology"]
    keys = (
        "arc_fraction",
        "visible_fraction",
        "weak_arc_fraction",
        "weak_arc_beams",
        "roughness",
        "contrast_sigma",
        "contrast_ratio",
        "ridge_mad",
    )

    def available(prefix):
        return all(_is_finite(row.get(prefix + key)) for key in keys)

    def plausible(prefix):
        if not available(prefix):
            return False
        m = {key: row[prefix + key] for key in keys}
        return (
            m["weak_arc_fraction"] >= limits["weak_arc"]
            and m["weak_arc_beams"] >= limits["weak_beams"]
            and m["roughness"] <= limits["weak_roughness_max"]
            and m["contrast_sigma"] >= limits["weak_sigma"]
            and m["contrast_ratio"] >= limits["weak_ratio"]
            and m["ridge_mad"] <= limits["weak_mad_max"]
            and (
                m["arc_fraction"] >= limits["min_bright_arc"]
                or (
                    m["weak_arc_fraction"] >= limits["clear_arc"]
                    and m["visible_fraction"] >= limits["weak_coverage"]
                )
            )
        )

    raw = plausible("original_")
    if not raw:
        if plausible(""):
            return "marginal", ["residual_only"]
        return "unclear", ["insufficient_ridge"]

    extra = (
        "original_mid_snr",
        "original_high_ratio",
        "original_peak_scale",
        "original_cavity_depth",
        "radius_beams",
    )
    if (
        not all(_is_finite(row.get(k)) for k in extra)
        or row["original_peak_scale"] <= 0
    ):
        return "marginal", ["missing_context"]

    arc = row["original_arc_fraction"]
    coverage = row["original_visible_fraction"]
    flags = []
    if (
        row["original_weak_arc_fraction"] < limits["clear_arc"]
        or arc < limits["min_bright_arc"]
        or coverage < limits["clear_coverage"]
    ):
        flags.append("short_arc")
    if (
        row["original_contrast_sigma"] < limits["clear_sigma"]
        or row["original_contrast_ratio"] < limits["clear_ratio"]
    ):
        flags.append("low_contrast")
    if (
        row["original_cavity_depth"] / row["original_peak_scale"]
        < limits["clear_cavity"]
    ):
        flags.append("shallow_cavity")
    if (
        row["original_ridge_mad"] > limits["clear_mad_max"]
        or row["original_roughness"] > limits["clear_roughness_max"]
    ):
        flags.append("irregular_ridge")
    if _visibility(row, limits) < limits["clear_visibility"]:
        flags.append("low_visibility")
    return ("marginal" if flags else "clear"), flags


def visual_grade(row: dict, cfg: dict) -> dict:
    """Use the current V7 shape grade. Only the brightness penalty may be waived."""
    clear = row["quality_tier"] == "clear"
    reason = "clear_structure" if clear else row["quality_flags"]
    if (
        reason == "low_visibility"
        and row["original_contrast_sigma"] >= cfg["visual"]["faint_contrast_sigma"]
        and _visibility(row, cfg["morphology"], weight_brightness=False)
        >= cfg["morphology"]["clear_visibility"]
    ):
        clear = True
        reason = "distinct_local_contrast"
    return {
        "visual_score": int(clear),
        "visual_class": "clear" if clear else "tentative",
        "visual_reason": reason,
    }


def evaluate_quality_tier(row: dict, cfg: dict) -> tuple[str, list[str]]:
    """Use legacy quality only for pre-profile catalogs with no arc measurements."""
    if "original_arc_fraction" not in row and "arc_fraction" not in row:
        return _legacy_quality_tier(row, cfg)
    return _morphology(row, cfg)


def grade_candidate(row: dict, cfg: dict, *, validate=None) -> dict:
    """Grade once. Live fits supply lazy CV, replays use stored measurements."""
    decision = _detection_decision(row, cfg, validate)
    if "original_arc_fraction" in row or "arc_fraction" in row:
        quality, flags = _morphology(row, cfg)
        decision.update(
            morphology_score={"clear": 2, "marginal": 1, "unclear": 0}[quality],
            quality_tier=quality,
            quality_flags=",".join(flags),
        )
    else:
        decision["morphology_score"] = None
        if decision["tier"] == "result":
            quality, flags = _legacy_quality_tier(row, cfg)
            if flags and cfg["scoring"].get("demote_borderline_to_unconfirmed", False):
                decision.update(
                    tier="unconfirmed_result",
                    reason="precision_review:" + ",".join(flags),
                    precision_validated=False,
                    precision_failures=flags,
                )
                quality = "unconfirmed"
            decision.update(quality_tier=quality, quality_flags=",".join(flags))
    return decision


def _detection_decision(row: dict, cfg: dict, validate=None) -> dict:
    """Combine baseline gates and 4-fold spatial CV gains."""
    base = evaluate_baseline_gate(row, cfg)
    if validate is not None:
        base["precision_control_error"] = "not_attempted_common_evidence_gate"
    if base["tier"] == "excluded":
        return base | dict(
            precision_validated=False,
            precision_failures=[base["reason"]],
            quality_tier="excluded",
            quality_flags="",
        )

    failures = check_cv_prerequisites(row, cfg)
    if base["tier"] != "result":
        failures.append("parent_evidence_not_high")
    if not failures:
        evidence = row
        if validate is not None:
            evidence = validate()
            base.pop("precision_control_error")
            base.update(evidence)
        margin = cfg["scoring"].get("cv_min_gain", abs(cfg["scoring"]["high_flat_max"]))
        for key in ("precision_cv_disk_gain", "precision_cv_blob_gain"):
            value = evidence.get(key)
            if not _is_finite(value) or value < float(margin):
                failures.append(key)
    if failures:
        return base | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(failures),
            precision_validated=False,
            precision_failures=failures,
            quality_tier="unconfirmed",
            quality_flags="",
        )

    return base | dict(
        tier="result",
        reason="original_wall_and_nonring_predictive_controls",
        precision_validated=True,
        precision_failures=[],
    )


def _coerce_csv_row(raw_row: dict[str, str]) -> dict:
    out: dict = {}
    for k, v in raw_row.items():
        if v == "":
            out[k] = None
        elif v in ("True", "False"):
            out[k] = v == "True"
        else:
            try:
                out[k] = float(v) if any(ch in v for ch in ".eE") else int(v)
            except (ValueError, TypeError):
                out[k] = v
    return out


def rescore_catalog_rows(rows: list[dict], cfg: dict) -> list[dict]:
    """Re-evaluate exported catalog rows under updated scoring thresholds."""
    rescored = []
    for raw_row in rows:
        row = (
            _coerce_csv_row(raw_row)
            if any(isinstance(v, str) for v in raw_row.values())
            else dict(raw_row)
        )
        decision = grade_candidate(row, cfg)
        result = row | decision
        if result["tier"] == "result" and result["morphology_score"] is not None:
            result.update(visual_grade(result, cfg))
        else:
            for key in ("visual_score", "visual_class", "visual_reason"):
                result.pop(key, None)
        rescored.append(result)
    return rescored
