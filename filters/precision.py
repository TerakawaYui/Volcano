"""Spatial block cross-validation against non-ring morphologies and quality grading."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, nnls

from filters.joint_model import grade, shell_template
from filters.recovery import recovery_grade

FWHM_TO_SIGMA = 2.354820045


def base_grade(row, cfg):
    return (
        recovery_grade(row, cfg)
        if row.get("confirmation_route") == "original_pixels_spatial_holdout"
        else grade(row, cfg)
    )


def common_failures(row, cfg):
    """Check baseline SNR and observed wall completeness prerequisites."""
    failures = []
    if not row.get("wall_center_safe", False):
        failures.append("wall_geometry_not_remeasured")

    def minimum(key, value):
        actual = row.get(key)
        if (
            not isinstance(actual, (int, float, np.integer, np.floating))
            or not np.isfinite(actual)
            or actual < value
        ):
            failures.append(key)

    minimum("shell_snr", cfg["high_snr"])
    for key in ("fraction", "peak", "context_contrast"):
        minimum("wall_" + key, cfg["wall"]["high"][key])
    minimum("original_wall_fraction", cfg["wall"]["high"]["fraction"])
    return failures


def evaluate_quality_tier(row, cfg):
    """Assign dimensionless morphological quality tiers (`gold`, `silver`, `borderline`)."""
    qcfg = cfg.get("quality", {})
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

    min_r_bm = float(qcfg.get("gold_min_radius_beams", 1.0))
    min_snr = float(qcfg.get("gold_min_snr", 10.0))
    min_blob = float(qcfg.get("gold_min_blob_gain", 0.12))
    cav_ov = float(qcfg.get("gold_cavity_override", 3.5))
    drop_ov = float(qcfg.get("gold_inner_drop_override", 3.0))
    arc_part = float(qcfg.get("gold_arc_min_participation", 48.0))

    bflags = []
    if (
        r_beams is not None
        and r_beams < min_r_bm
        and blob_g < float(qcfg.get("borderline_subbeam_blob_gain", 0.15))
    ):
        bflags.append("subbeam_low_blob_gain")
    if (
        mode == "arc"
        and part < float(qcfg.get("borderline_sparse_arc_participation", 44.0))
        and src_cnt >= 1
    ):
        bflags.append("sparse_arc_crowded")
    if (
        mode == "arc"
        and snr < float(qcfg.get("borderline_low_snr_arc", 10.5))
        and blob_g < min_blob
    ):
        bflags.append("low_snr_arc_blob_ambiguity")

    if bflags:
        return "borderline", bflags

    is_gold = (
        (r_beams is None or r_beams >= min_r_bm)
        and snr >= min_snr
        and (mode == "full" or part >= arc_part)
        and (blob_g >= min_blob or (cav >= cav_ov and in_drop >= drop_ov))
    )
    return ("gold" if is_gold else "silver"), []


def precision_grade(row, cfg):
    """Combine wall criteria, non-ring holdout gains, and quality sub-tiering."""
    weak = grade(row, cfg)
    if weak["tier"] == "excluded":
        return weak | dict(
            precision_validated=False,
            precision_failures=[weak["reason"]],
            quality_tier="excluded",
            quality_flags="",
        )

    parent = base_grade(row, cfg)
    if parent["tier"] == "excluded":
        return parent | dict(
            precision_validated=False,
            precision_failures=[parent["reason"]],
            quality_tier="excluded",
            quality_flags="",
        )

    failures = common_failures(row, cfg)
    if parent["tier"] != "result":
        failures.append("parent_evidence_not_high")
    if failures:
        return parent | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(failures),
            precision_validated=False,
            precision_failures=failures,
            quality_tier="unconfirmed",
            quality_flags="",
        )

    margin = abs(cfg["high_flat_max"])
    for key in ("precision_cv_disk_gain", "precision_cv_blob_gain"):
        value = row.get(key)
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < margin
        ):
            failures.append(key)
    if failures:
        return parent | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(failures),
            precision_validated=False,
            precision_failures=failures,
            quality_tier="unconfirmed",
            quality_flags="",
        )

    qtier, bflags = evaluate_quality_tier(row, cfg)
    if bflags and cfg.get("quality", {}).get("demote_borderline_to_unconfirmed", False):
        return parent | dict(
            tier="unconfirmed_result",
            reason="precision_review:" + ",".join(bflags),
            precision_validated=False,
            precision_failures=bflags,
            quality_tier="unconfirmed",
            quality_flags=",".join(bflags),
        )

    return parent | dict(
        tier="result",
        reason="original_wall_and_nonring_predictive_controls",
        precision_validated=True,
        precision_failures=[],
        quality_tier=qtier,
        quality_flags=",".join(bflags),
    )


def compare_nonring(raw, row, beam, cfg):
    """Compare ring, filled disk, and 1- or 2-component elongated Gaussian models via 4-fold CV."""
    x0, y0 = row["_origin"]
    ny, nx = row["_model_shape"]
    seed = row["_seed"]

    yy, xx = np.indices((ny, nx), dtype=float)
    xx += x0
    yy += y0
    half = math.ceil(max(1.8 * seed["r"], seed["r"] + 3 * beam))

    original = raw[y0 : y0 + ny, x0 : x0 + nx].astype(float) / row["noise"]
    valid = np.isfinite(original) & (np.hypot(xx - seed["x"], yy - seed["y"]) <= half)

    X = np.column_stack(
        (
            np.ones(valid.sum()),
            (xx[valid] - seed["x"]) / half,
            (yy[valid] - seed["y"]) / half,
        )
    )
    y = original[valid]
    vx = xx[valid]
    vy = yy[valid]
    bsigma = beam / FWHM_TO_SIGMA

    positions = row.get("_source_positions", [])
    if not positions:
        positions = [[seed["x"], seed["y"]]]
    psfs = np.column_stack(
        [
            np.exp(-0.5 * ((vx - sx) ** 2 + (vy - sy) ** 2) / bsigma**2)
            for sx, sy in positions
        ]
    )

    r = seed["r"]
    max_r_px = float(cfg.get("max_radius_px", 34.0))
    delta = max(0.65 * beam, 0.18 * r)
    lo = np.array(
        [seed["x"] - delta, seed["y"] - delta, max(2.35, 0.5 * r), -0.34, -0.34, 0.3]
    )
    hi = np.array(
        [
            seed["x"] + delta,
            seed["y"] + delta,
            min(max_r_px, 1.65 * r),
            0.34,
            0.34,
            max(1.0, min(0.5 * r, 2.2 * beam)),
        ]
    )

    initial = np.asarray(row["_parameters"], float)
    modulated = "angular_modulation" in row
    if modulated:
        initial = np.r_[initial, row["angular_modulation"], row["angular_phase"]]
        lo = np.r_[lo, 0.0, -np.pi]
        hi = np.r_[hi, 0.95, np.pi]
    support = (row["support_mode"], row["phase"], row["arc_angle"])

    block = max(1, int(np.ceil(beam)))
    folds = ((vx // block + 2 * (vy // block)) % 4).astype(int)
    if any(np.sum(folds == k) < 8 or np.sum(folds != k) < 30 for k in range(4)):
        return dict(
            precision_cv_disk_gain=float("-inf"),
            precision_cv_blob_gain=float("-inf"),
            precision_control_error="insufficient_fold_pixels",
        )

    def shell(p, disk=False):
        if not disk:
            return shell_template(
                xx, yy, *p[:6], beam, support, modulation=p[6:] if modulated else None
            )[valid, None]
        cx, cy, r_fit, e1, e2, width = p[:6]
        dx = xx - cx
        dy = yy - cy
        rho = np.sqrt(
            np.maximum((1 + e1) * dx * dx + 2 * e2 * dx * dy + (1 - e1) * dy * dy, 0.0)
        )
        t = 1 / (1 + np.exp(np.clip((rho - r_fit) / width, -80, 80)))
        if modulated:
            t *= 1 + p[6] * rho / np.sqrt(rho * rho + beam * beam) * np.cos(
                np.arctan2(dy, dx) - p[7]
            )
        t = gaussian_filter(t, bsigma, mode="constant")
        t /= max(t.max(), 1e-20)
        return t[valid, None]

    def blobs(p):
        parts = []
        for cx, cy, lx, ly, angle in np.reshape(p, (-1, 5)):
            dx = vx - cx
            dy = vy - cy
            ca = np.cos(angle)
            sa = np.sin(angle)
            sx2 = np.exp(2 * lx) + bsigma**2
            sy2 = np.exp(2 * ly) + bsigma**2
            parts.append(
                np.exp(
                    -0.5
                    * ((ca * dx + sa * dy) ** 2 / sx2 + (-sa * dx + ca * dy) ** 2 / sy2)
                )
            )
        return np.column_stack(parts)

    losses = {name: [] for name in ("ring", "disk", "gaussian", "two_gaussians")}
    for k in range(4):
        train = folds != k
        test = ~train
        Q = np.linalg.qr(X[train], mode="reduced")[0]
        yp = y[train] - Q @ (Q.T @ y[train])

        def fit(template, start, lower, upper):
            def residual(p, details=False):
                T = np.column_stack((psfs, template(p)))
                tt = T[train]
                projected = tt - Q @ (Q.T @ tt)
                coef, _ = nnls(projected, yp, maxiter=500)
                beta = np.linalg.lstsq(X[train], y[train] - tt @ coef, rcond=None)[0]
                error = y - X @ beta - T @ coef
                return error if details else error[train]

            optimum = least_squares(
                residual,
                np.clip(start, lower + 1e-8, upper - 1e-8),
                bounds=(lower, upper),
                max_nfev=35,
                ftol=2e-3,
                xtol=2e-3,
                gtol=2e-3,
            )
            error = residual(optimum.x, True)
            return float(error[test] @ error[test])

        losses["ring"].append(fit(lambda p: shell(p), initial, lo, hi))
        losses["disk"].append(fit(lambda p: shell(p, True), initial, lo, hi))

        # Seed Gaussian lobe centres from peak training-fold residuals separated by >= 1 beam
        baseline = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        residual = y - X @ baseline
        allowed = np.where(train, residual, -np.inf)
        first = int(np.argmax(allowed))
        second_allowed = np.where(
            np.hypot(vx - vx[first], vy - vy[first]) >= beam, allowed, -np.inf
        )
        second = (
            int(np.argmax(second_allowed))
            if np.isfinite(second_allowed).any()
            else first
        )

        lower = np.array(
            [seed["x"] - half, seed["y"] - half, math.log(0.25), math.log(0.25), -np.pi]
        )
        upper = np.array(
            [
                seed["x"] + half,
                seed["y"] + half,
                math.log(2 * half),
                math.log(2 * half),
                np.pi,
            ]
        )
        starts = [
            np.array(
                [
                    vx[j],
                    vy[j],
                    math.log(max(1.0, r / 2)),
                    math.log(max(1.0, r / 2)),
                    0.0,
                ]
            )
            for j in (first, second)
        ]

        losses["gaussian"].append(fit(blobs, starts[0], lower, upper))
        losses["two_gaussians"].append(
            fit(
                blobs, np.r_[starts[0], starts[1]], np.tile(lower, 2), np.tile(upper, 2)
            )
        )

    sums = {name: sum(values) for name, values in losses.items()}
    blob_name = min(("gaussian", "two_gaussians"), key=lambda name: sums[name])
    return dict(
        precision_cv_ring_sse=sums["ring"],
        precision_cv_disk_sse=sums["disk"],
        precision_cv_blob_sse=sums[blob_name],
        precision_best_nonring_blob=blob_name,
        precision_cv_disk_gain=1 - sums["ring"] / max(sums["disk"], 1e-20),
        precision_cv_blob_gain=1 - sums["ring"] / max(sums[blob_name], 1e-20),
        precision_fold_losses=losses,
        precision_control_error="",
    )


def assess_candidate(raw, row, beam, cfg):
    """Run non-ring spatial holdout comparison on eligible candidates and grade."""
    for key in list(row):
        if key.startswith("precision_cv_") or key in (
            "precision_fold_losses",
            "precision_best_nonring_blob",
        ):
            row.pop(key)

    row.update(
        precision_checked=True,
        precision_version="center_safe_nonring_v1",
        beam_fwhm_px=float(beam),
        radius_beams=float(row["r"] / beam),
    )

    parent = base_grade(row, cfg)
    if parent["tier"] == "result" and not common_failures(row, cfg):
        try:
            row.update(compare_nonring(raw, row, beam, cfg))
        except Exception as error:
            row["precision_control_error"] = repr(error)
    else:
        row["precision_control_error"] = "not_attempted_common_evidence_gate"

    row.update(precision_grade(row, cfg))
    return row


def reassess_candidate(raw, row, beam, cfg):
    """Recompute wall profiles on a cached candidate fit and apply `assess_candidate`."""
    from filters.full_ring import original_evidence
    from filters.wall import measure_wall

    row.update(measure_wall(raw, row, beam))
    row.update(original_evidence(raw, row, beam))
    row["original_wall_veto"] = (
        row["original_wall_fraction"] < cfg["full_ring"]["min_original_weak_fraction"]
        or row["original_wall_inner_drop"] < 0.25
    )
    return assess_candidate(raw, row, beam, cfg)
