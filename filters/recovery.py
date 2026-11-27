"""Spatial holdout full-ring refitting and grading for candidate recovery."""

import numpy as np

from filters.full_ring import fit_alternative, original_evidence
from filters.wall import measure_wall


def recovery_grade(row, cfg):
    """Evaluate wall, curvature, and spatial holdout disk-gain thresholds."""
    failures = []

    def lower(key, limit):
        value = row.get(key)
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < limit
        ):
            failures.append(key)

    def upper(key, limit):
        value = row.get(key)
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value > limit
        ):
            failures.append(key)

    if not row.get("envelope_supported", False):
        failures.append("no_bright_envelope")

    for key, limit in cfg["wall"]["weak"].items():
        lower("wall_" + key, limit)
    for key in ("fraction", "inner_drop", "outer_drop"):
        lower("original_wall_" + key, cfg["wall"]["weak"][key])
    for key in ("retention", "sagitta_beams"):
        lower("wall_" + key, cfg["wall"]["high"][key])

    lower("shell_snr", cfg["weak_snr"])
    lower("effective_arc_beams", cfg["high_arc_beams"])
    lower("cv_disk_gain", cfg["full_ring"]["min_cv_disk_gain"])
    upper("flat_advantage", cfg["high_flat_max"])
    upper("flat_advantage_legacy", cfg["weak_flat_max"])
    upper("clump_advantage", cfg["high_clump_max"])

    shift = row.get("background_center_shift", np.inf) / max(
        1.0, row.get("wall_context_scatter", 1.0)
    )
    if not np.isfinite(shift) or abs(shift) > cfg["high_background_shift_max"]:
        failures.append("background_context_shift")

    return dict(
        tier="unconfirmed_result" if failures else "result",
        reason=(
            "recovery_validation_failed"
            if failures
            else "original_pixels_predictive_ring_evidence"
        ),
        recovery_failures=failures,
        background_context_shift=float(shift),
        recovery_validated=not failures,
    )


def validate_original(raw, b, s, emission, row, beam, power, cfg, envelopes, origin):
    """Refit a modulated full-ring model on unsubtracted pixels and run holdout checks."""
    extra = fit_alternative(
        raw,
        b,
        s,
        emission,
        row["_seed"],
        beam,
        power,
        cfg,
        row["_parameters"],
        return_unvalidated=True,
    )
    if extra is None:
        return None

    extra["envelope_supported"] = bool(
        envelopes.matches(
            extra["x"] + origin[0], extra["y"] + origin[1], extra["r"], beam
        )
    )
    extra.update(measure_wall(raw, extra, beam))
    extra.update(original_evidence(raw, extra, beam))
    extra.update(recovery_grade(extra, cfg))
    extra["confirmation_route"] = "original_pixels_spatial_holdout"

    from filters.precision import assess_candidate

    return assess_candidate(raw, extra, beam, cfg)
