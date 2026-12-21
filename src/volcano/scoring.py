"""V8 selection. Detection never reads a class label, rank or visual threshold."""
from __future__ import annotations

import math
from collections.abc import Callable
from numbers import Real

VERSION = "v8"
GAINS = ("precision_cv_disk_gain", "precision_cv_blob_gain")


def finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _below(row: dict, limits: dict) -> list[str]:
    return [key for key, limit in limits.items()
            if not finite(row.get(key)) or row[key] < limit]


def proposal_failure(row: dict, cfg: dict) -> str:
    """Reject fit artifacts before defining the candidate population."""
    if not row.get("envelope_supported") or row.get("original_wall_veto"):
        return "unsupported_fit"
    if not row.get("wall_center_safe"):
        return "invalid_geometry"
    weak = cfg["wall"]["weak"]
    scoring = cfg["scoring"]
    missing = _below(row, {
        **{"wall_" + k: v for k, v in weak.items()},
        "shell_snr": scoring["weak_snr"],
        "effective_arc_beams": scoring["weak_arc_beams"],
        "original_wall_fraction": cfg["modulated_ring"]["min_original_weak_fraction"],
        "original_wall_inner_drop": 0.25,
    })
    if missing:
        return missing[0]
    for key, limit in (("flat_advantage_legacy", scoring["weak_flat_max"]),
                       ("clump_advantage", scoring["weak_clump_max"])):
        if not finite(row.get(key)) or row[key] > limit:
            return key
    return ""


def signal_failures(row: dict, cfg: dict) -> list[str]:
    """Check direct wall evidence on both maps before any expensive validation."""
    s = cfg["scoring"]
    closed = finite(row.get("original_wall_fraction")) and math.isclose(
        row["original_wall_fraction"], 1., abs_tol=1e-9
    )
    limits = {
        "shell_snr": s["weak_snr"] if closed else s["high_snr"],
        "wall_context_contrast": s["closed_contrast"] if closed else s["contrast"],
        "wall_run_beams": s["run_beams"],
    }
    for prefix in ("", "original_"):
        limits[prefix + "wall_fraction"] = s["wall_fraction"]
        limits[prefix + "wall_inner_drop"] = s["inner_drop"]
    failures = _below(row, limits)
    if not finite(row.get("clump_advantage")) or row["clump_advantage"] > s["clump_max"]:
        failures.append("clump_advantage")
    return failures


def model_failures(row: dict, cfg: dict) -> tuple[str, list[str]]:
    """Both controls are mandatory. A disputed fit needs stronger direct evidence."""
    if row.get("precision_control_error") or not all(finite(row.get(k)) for k in GAINS):
        return "unavailable", ["invalid_cv"]
    disk, blob = (row[k] for k in GAINS)
    s = cfg["scoring"]
    if max(disk, blob) > 1 or disk < s["disk_floor"] or blob < s["blob_floor"]:
        return "incompatible", ["cv_outside_tolerance"]
    if min(disk, blob) >= s["cv_min_gain"]:
        return "preferred", []
    limits = cfg["contested"]
    failures = _below(row, {
        "wall_run_beams": limits["run_beams"],
        "original_weak_arc_fraction": limits["arc_fraction"],
        "original_contrast_ratio": limits["contrast_ratio"],
    })
    if not finite(row.get("original_roughness")) or row["original_roughness"] > limits["roughness"]:
        failures.append("original_roughness")
    return "contested", failures


def detect(row: dict, cfg: dict, validate: Callable | None = None) -> dict:
    """One admission decision shared by live search and checkpoint replay."""
    rejected = proposal_failure(row, cfg)
    failures = [rejected] if rejected else signal_failures(row, cfg)
    status = "not_required"
    evidence = {}
    if not failures:
        if validate is not None:
            evidence = validate()
        status, failures = model_failures(evidence if validate is not None else row, cfg)
    passed = not failures
    return dict(
        **evidence,
        selection_version=VERSION,
        tier="excluded" if rejected else ("result" if passed else "unconfirmed_result"),
        detection_passed=passed,
        reason=",".join(failures) if failures else "wall_and_model_evidence",
        cv_status=status,
        cv_preferred=status == "preferred",
    )


def classify(row: dict, cfg: dict) -> dict:
    """Only admitted detections receive a visual label. No tier changes here."""
    if row.get("tier") != "result" or row.get("detection_passed") is not True:
        return dict(visual_class="", visual_reason="", visual_score=None)
    m = cfg["morphology"]
    failures = _below(row, {
        "original_visible_fraction": m["coverage"],
        "original_arc_fraction": m["arc"],
        "relative_depth": m["depth"],
    })
    return dict(visual_class="tentative" if failures else "clear",
                visual_reason=",".join(failures) or "supported_rim",
                visual_score=int(not failures))


def grade_candidate(row: dict, cfg: dict, *, validate: Callable | None = None) -> dict:
    decision = detect(row, cfg, validate)
    return decision | classify(row | decision, cfg)


def priority(row: dict) -> tuple:
    """Order fits by detection, model support and wall evidence, never clarity."""
    preferred = row.get("cv_preferred", False)
    margin = min(row[k] for k in GAINS) if preferred else 0.
    return (row["tier"] != "result", not preferred, -margin,
            -row["original_wall_fraction"], -row["shell_snr"], row.get("rank", 0))

