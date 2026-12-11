"""Acceptance gates, dimensionless quality grading, and catalog re-scoring.

Maps to Paper Section 2.3 (Quality Scoring and Threshold Evaluation).
All acceptance and grading thresholds live here and in ``configs/default.json``
under the ``scoring`` and ``wall`` sections so new scoring formulas can be
tested via ``volcano score`` without re-running FITS fitting.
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


def evaluate_quality_tier(row: dict, cfg: dict) -> tuple[str, list[str]]:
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


def grade_candidate(row: dict, cfg: dict) -> dict:
    """Combine baseline gates, 4-fold spatial CV gains, and quality tiering."""
    base = evaluate_baseline_gate(row, cfg)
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
    if failures:
        return base | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(failures),
            precision_validated=False,
            precision_failures=failures,
            quality_tier="unconfirmed",
            quality_flags="",
        )

    cv_margin = float(
        cfg["scoring"].get("cv_min_gain", abs(cfg["scoring"]["high_flat_max"]))
    )
    for key in ("precision_cv_disk_gain", "precision_cv_blob_gain"):
        value = row.get(key)
        if not _is_finite(value) or value < cv_margin:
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

    qtier, flags = evaluate_quality_tier(row, cfg)
    if flags and cfg["scoring"].get("demote_borderline_to_unconfirmed", False):
        return base | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(flags),
            precision_validated=False,
            precision_failures=flags,
            quality_tier="unconfirmed",
            quality_flags=",".join(flags),
        )

    return base | dict(
        tier="result",
        reason="original_wall_and_nonring_predictive_controls",
        precision_validated=True,
        precision_failures=[],
        quality_tier=qtier,
        quality_flags=",".join(flags),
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
        row = _coerce_csv_row(raw_row) if any(isinstance(v, str) for v in raw_row.values()) else dict(raw_row)
        decision = grade_candidate(row, cfg)
        rescored.append(row | decision)
    return rescored
