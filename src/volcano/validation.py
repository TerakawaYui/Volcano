"""Stage 3: Image-plane morphological validation and 4-fold spatial cross-validation.

Maps to Paper Section 2.2 Stage 3 (Equation 6):
  1. Center-safe outward radial wall profiling before and after PSF subtraction.
  2. 4-fold beam-sized spatial-block CV against filled disk, 1G, and 2G models.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, nnls

from volcano.templates import (
    FWHM_TO_SIGMA,
    angular_support_mask,
    disk_template,
    elliptical_radius,
    shell_template,
)


def reconstruct_fields(
    raw: np.ndarray, row: dict, beam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return background-subtracted maps before and after PSF removal (noise units)."""
    x0, y0 = row["_origin"]
    ny, nx = row["_model_shape"]
    seed = row["_seed"]
    noise = row["noise"]

    yy, xx = np.indices((ny, nx))
    xx = xx + x0
    yy = yy + y0
    half = math.ceil(max(1.8 * seed["r"], seed["r"] + 3.0 * beam))

    out = row["_outside_background_beta"]
    rout = row["background_outer"]
    background = (
        out[0] + out[1] * (xx - seed["x"]) / rout + out[2] * (yy - seed["y"]) / rout
    )
    beta = row["_joint_background_beta"]
    background += noise * (
        beta[0] + beta[1] * (xx - seed["x"]) / half + beta[2] * (yy - seed["y"]) / half
    )

    sources = np.zeros((ny, nx))
    sigma_px = beam / FWHM_TO_SIGMA
    for amplitude, (sx, sy) in zip(row["_coefficients"][:-1], row["_source_positions"]):
        sources += (
            noise
            * amplitude
            * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / sigma_px**2)
        )

    before = (raw[y0 : y0 + ny, x0 : x0 + nx] - background) / noise
    return before, before - sources / noise


def _longest_periodic_run(good: np.ndarray) -> int:
    best = run = 0
    for value in np.tile(good, 2):
        run = run + 1 if value else 0
        best = max(best, run)
    return min(best, len(good))


def _arc_metrics(
    ds, beam, peak, inner_drop, outer_drop, offset, usable, scatter, background, field
):
    """Describe the whole visible ellipse, independent of fitted angular support."""
    perimeter = float(ds.sum())
    finite = np.isfinite(peak)
    scale = (
        max(1.0, float(np.percentile(peak[finite], 90)) - background)
        if finite.any()
        else 1.0
    )
    contrast = np.minimum(inner_drop, outer_drop)
    bright = peak - background
    strong = (
        usable
        & (bright >= max(2.0 * scatter, 0.25 * scale))
        & (contrast >= max(1.0 * scatter, 0.12 * scale))
    )
    weak = usable & (bright >= 1.0 * scatter) & (contrast >= 0.25 * scatter)

    def longest(mask):
        # Weight by arc length and join runs crossing the angle origin.
        if mask.all():
            return 1.0
        start = int(np.argmin(mask))
        run = best = 0.0
        for valid, length in zip(np.roll(mask, -start), np.roll(ds, -start)):
            run = run + length if valid else 0.0
            best = max(run, best)
        return float(best / perimeter)

    def median(values):
        return float(np.median(values[weak])) if weak.any() else 0.0

    # Compare azimuths roughly 0.8 beam apart using mean sample spacing.
    # Normalize by the ridge P90; field P99.5 captures nearby bright sources.
    front = np.where(finite, np.maximum(bright, 0), 0.0)
    step = max(1, round(0.8 * beam * len(ds) / perimeter))
    roughness = np.mean(np.abs(front - np.roll(front, step))) / scale
    pixels = field[np.isfinite(field)]
    high = float(np.percentile(pixels, 99.5)) - background if pixels.size else 0.0
    weak_arc = longest(weak)
    return dict(
        roughness=float(roughness),
        mid_snr=float(np.median(front)) / scatter,
        high_ratio=scale / max(1.0, high),
        arc_fraction=longest(strong),
        visible_fraction=float(ds[strong].sum() / perimeter),
        weak_arc_fraction=weak_arc,
        weak_arc_beams=weak_arc * perimeter / beam,
        ridge_mad=median(np.abs(offset - median(offset))) / beam,
        contrast_sigma=median(contrast) / scatter,
        contrast_ratio=median(contrast) / scale,
        peak_scale=scale,
    )


def measure_wall(raw: np.ndarray, row: dict, beam: float) -> dict:
    """Sample center-safe outward normal profiles around the fitted ellipse."""
    original, residual = reconstruct_fields(raw, row, beam)
    n = max(24, int(math.ceil(4.0 * np.pi * row["major"] / beam)))
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    e1, e2, r = row["e1"], row["e2"], row["r"]
    radii = r / np.sqrt(1.0 + e1 * np.cos(2.0 * theta) + e2 * np.sin(2.0 * theta))
    x = radii * np.cos(theta)
    y = radii * np.sin(theta)

    # Unit outward normal from the gradient of the quadratic ellipse form
    nx = (1.0 + e1) * x + e2 * y
    ny = e2 * x + (1.0 - e1) * y
    norm = np.hypot(nx, ny)
    nx /= norm
    ny /= norm

    ds = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
    perimeter = float(ds.sum())

    d = max(0.85 * beam, min(1.5 * beam, 1.5 * row["width"]))
    offsets = np.linspace(-1.4 * d, 1.4 * d, 21)
    x0, y0 = row["_origin"]

    # Clamp inward offsets at 95% of chord to origin so compact rings never cross center
    inward_limit = 0.95 * (x * nx + y * ny)
    safe_offsets = np.maximum(offsets[None, :], -inward_limit[:, None])

    profiles = []
    for image in (original, residual):
        samples = []
        for tangent in (-0.2 * beam, 0.0, 0.2 * beam):
            xx = (
                row["x"]
                - x0
                + x[:, None]
                + nx[:, None] * safe_offsets
                - ny[:, None] * tangent
            )
            yy = (
                row["y"]
                - y0
                + y[:, None]
                + ny[:, None] * safe_offsets
                + nx[:, None] * tangent
            )
            samples.append(
                map_coordinates(image, [yy, xx], order=1, mode="constant", cval=np.nan)
            )
        profiles.append(np.mean(samples, axis=0))

    raw_profile, profile = profiles

    yy, xx = np.indices(residual.shape)
    distance = np.hypot(xx + x0 - row["x"], yy + y0 - row["y"])
    outside = np.isfinite(residual) & (
        distance >= r + max(1.5 * beam, 2.0 * row["width"])
    )
    context = residual[outside]
    context_scatter = 1.0
    context_center = 0.0
    if context.size >= 30:
        context_center = float(np.median(context))
        context_scatter = max(
            1.0,
            1.4826 * float(np.median(np.abs(context - context_center))),
            0.15 * float(np.std(context)),
        )

    central = np.abs(offsets) <= 0.55 * beam
    masked = np.where(central[None, :] & np.isfinite(profile), profile, -np.inf)
    peak_index = np.argmax(masked, axis=1)
    index = np.arange(n)

    peak = profile[index, peak_index]
    raw_peak = raw_profile[index, peak_index]
    inner = np.median(profile[:, offsets <= -0.8 * d], axis=1)
    outer = np.median(profile[:, offsets >= 0.8 * d], axis=1)
    inner_drop = peak - inner
    outer_drop = peak - outer

    local_peak = (
        (peak_index > 0)
        & (peak_index < len(offsets) - 1)
        & (peak >= profile[index, np.maximum(0, peak_index - 1)])
        & (peak >= profile[index, np.minimum(len(offsets) - 1, peak_index + 1)])
    )
    supported = angular_support_mask(
        theta, row["support_mode"], row["phase"], row["arc_angle"]
    )
    finite = np.isfinite(profile).all(axis=1) & np.isfinite(raw_profile).all(axis=1)
    good = (
        supported
        & finite
        & local_peak
        & (peak >= 1.0)
        & (inner_drop >= 0.25)
        & (outer_drop >= 0.5)
    )

    run = _longest_periodic_run(good)
    run_beams = run / n * perimeter / beam
    angle = min(np.pi, 2.0 * np.pi * run / n)
    sagitta = r * (1.0 - np.cos(angle / 2.0)) / beam
    use = supported & finite

    def median(values):
        return float(np.median(values[use])) if use.any() else 0.0

    retention = np.maximum(peak, 0.0) / np.maximum(raw_peak, 1e-8)
    return dict(
        **_arc_metrics(
            ds,
            beam,
            peak,
            inner_drop,
            outer_drop,
            offsets[peak_index],
            finite & local_peak,
            context_scatter,
            context_center,
            residual,
        ),
        wall_center_safe=True,
        wall_inward_clipped_fraction=float(np.mean(safe_offsets != offsets[None, :])),
        wall_fraction=float(np.sum(ds[good]) / perimeter),
        wall_run_beams=float(run_beams),
        wall_sagitta_beams=float(sagitta),
        wall_peak=median(peak),
        wall_inner_drop=median(inner_drop),
        wall_outer_drop=median(outer_drop),
        wall_retention=median(np.clip(retention, 0.0, 1.0)),
        wall_context_contrast=(
            (median(peak) - context_center) / context_scatter
            if context.size >= 30
            else 0.0
        ),
        wall_context_scatter=float(context_scatter),
        wall_context_pixels=int(context.size),
        wall_radius_width_ratio=float(r / max(row["width"], 1e-8)),
        wall_valid_fraction=float(finite.mean()),
        _wall_angles=theta.tolist(),
        _wall_good=good.tolist(),
    )


def cavity_profile(original: np.ndarray, row: dict) -> dict:
    """Use bilinear interpolation only for tiny but sampled apertures."""
    yy, xx = np.indices(original.shape)
    cx, cy = row["x"] - row["_origin"][0], row["y"] - row["_origin"][1]
    rho = elliptical_radius(xx, yy, cx, cy, row["e1"], row["e2"]) / row["r"]
    inner = original[(rho < .3) & np.isfinite(original)]
    wall = original[(rho > .8) & (rho < 1.2) & np.isfinite(original)]
    depth, method = None, "insufficient"
    if len(wall) >= 10 and len(inner):
        if len(inner) < 3:
            center = map_coordinates(original, [[cy], [cx]], order=1,
                                     mode="constant", cval=np.nan, output=float)[0]
            method = "interpolated_center"
        else:
            center, method = np.median(inner), "aperture_median"
        if np.isfinite(center):
            depth = float(np.median(wall) - center)
        else:
            method = "insufficient"
    return dict(original_cavity_depth=depth, central_pixels=len(inner), depth_method=method)


def measure_original_wall(raw: np.ndarray, row: dict, beam: float) -> dict:
    """Evaluate wall completeness, radial drops, and cavity depth BEFORE PSF subtraction."""
    before = copy.deepcopy(row)
    before["_coefficients"] = [0.0] * len(row["_coefficients"][:-1]) + [
        row["_coefficients"][-1]
    ]
    measured = measure_wall(raw, before, beam)
    original, _ = reconstruct_fields(raw, row, beam)
    return dict(
        **{
            "original_" + key: measured[key]
            for key in (
                "arc_fraction",
                "visible_fraction",
                "weak_arc_fraction",
                "weak_arc_beams",
                "roughness",
                "mid_snr",
                "high_ratio",
                "ridge_mad",
                "contrast_sigma",
                "contrast_ratio",
                "peak_scale",
            )
        },
        original_wall_fraction=measured["wall_fraction"],
        original_wall_inner_drop=measured["wall_inner_drop"],
        original_wall_outer_drop=measured["wall_outer_drop"],
        **cavity_profile(original, row),
    )


def compare_nonring_cv(
    raw: np.ndarray, row: dict, beam: float, det_cfg: dict
) -> dict:
    """4-fold spatial-block CV comparing ring vs. filled disk, 1G, and 2G models."""
    x0, y0 = row["_origin"]
    ny, nx = row["_model_shape"]
    seed = row["_seed"]

    yy, xx = np.indices((ny, nx), dtype=float)
    xx += x0
    yy += y0
    half = math.ceil(max(1.8 * seed["r"], seed["r"] + 3.0 * beam))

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

    positions = row.get("_source_positions") or [[seed["x"], seed["y"]]]
    psfs = np.column_stack(
        [
            np.exp(-0.5 * ((vx - sx) ** 2 + (vy - sy) ** 2) / bsigma**2)
            for sx, sy in positions
        ]
    )

    r = seed["r"]
    max_r_px = float(det_cfg.get("max_radius_px", 34.0))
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

    def shell_or_disk(p, disk: bool = False):
        mod = (p[6], p[7]) if modulated else None
        if not disk:
            return shell_template(
                xx, yy, *p[:6], beam, support, modulation=mod
            )[valid, None]
        return disk_template(
            xx, yy, *p[:6], beam, modulation=mod, mode="constant"
        )[valid, None]

    def gaussian_blobs(p):
        parts = []
        for cx, cy, lx, ly, angle in np.reshape(p, (-1, 5)):
            dx = vx - cx
            dy = vy - cy
            ca = np.cos(angle)
            sa = np.sin(angle)
            sx2 = np.exp(2.0 * lx) + bsigma**2
            sy2 = np.exp(2.0 * ly) + bsigma**2
            parts.append(
                np.exp(
                    -0.5
                    * ((ca * dx + sa * dy) ** 2 / sx2 + (-sa * dx + ca * dy) ** 2 / sy2)
                )
            )
        return np.column_stack(parts)

    losses: dict[str, list[float]] = {
        name: [] for name in ("ring", "disk", "gaussian", "two_gaussians")
    }
    for k in range(4):
        train = folds != k
        test = ~train
        Q = np.linalg.qr(X[train], mode="reduced")[0]
        yp = y[train] - Q @ (Q.T @ y[train])

        def fit_fold(template_fn, start, lower, upper):
            def residual(p, details: bool = False):
                T = np.column_stack((psfs, template_fn(p)))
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

        losses["ring"].append(fit_fold(lambda p: shell_or_disk(p, False), initial, lo, hi))
        losses["disk"].append(fit_fold(lambda p: shell_or_disk(p, True), initial, lo, hi))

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
                math.log(2.0 * half),
                math.log(2.0 * half),
                np.pi,
            ]
        )
        starts = [
            np.array(
                [
                    vx[j],
                    vy[j],
                    math.log(max(1.0, r / 2.0)),
                    math.log(max(1.0, r / 2.0)),
                    0.0,
                ]
            )
            for j in (first, second)
        ]

        losses["gaussian"].append(fit_fold(gaussian_blobs, starts[0], lower, upper))
        losses["two_gaussians"].append(
            fit_fold(
                gaussian_blobs,
                np.r_[starts[0], starts[1]],
                np.tile(lower, 2),
                np.tile(upper, 2),
            )
        )

    sums = {name: sum(values) for name, values in losses.items()}
    blob_name = min(("gaussian", "two_gaussians"), key=lambda name: sums[name])
    return dict(
        precision_cv_ring_sse=sums["ring"],
        precision_cv_disk_sse=sums["disk"],
        precision_cv_blob_sse=sums[blob_name],
        precision_best_nonring_blob=blob_name,
        precision_cv_disk_gain=1.0 - sums["ring"] / max(sums["disk"], 1e-20),
        precision_cv_blob_gain=1.0 - sums["ring"] / max(sums[blob_name], 1e-20),
        precision_fold_losses=losses,
        precision_control_error="",
    )
