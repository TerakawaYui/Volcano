"""Optically thin projected 3D shell fitting for compact (`0.5-2 beam`) candidates."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares, nnls

from filters.full_ring import original_evidence
from filters.joint_model import LocalFit
from filters.wall import measure_wall

VERSION = "projected_compact_shell_v1"
ROUTE = "compact_projected_shell_holdout"
FWHM_TO_SIGMA = 2.354820045


def projected_template(xx, yy, p, beam, kind="shell", sampling=3):
    """Sub-pixel line-of-sight projection of a 3D shell, filled sphere, or disk convolved with the beam."""
    cx, cy, R, e1, e2, eta, a1, b1, a2, b2 = p
    ny, nx = xx.shape
    f = sampling

    x = xx[0, 0] + (np.arange(nx * f) + 0.5) / f - 0.5
    y = yy[0, 0] + (np.arange(ny * f) + 0.5) / f - 0.5
    dx = x[None, :] - cx
    dy = y[:, None] - cy

    q = np.maximum((1 + e1) * dx * dx + 2 * e2 * dx * dy + (1 - e1) * dy * dy, 0.0)
    rho = np.sqrt(q)
    angle = np.arctan2(dy, dx)

    if kind == "disk":
        field = 1 / (1 + np.exp(np.clip((rho - R) / 0.12, -80, 80)))
    else:
        field = np.sqrt(np.maximum(R * R - q, 0.0))
        if kind == "shell":
            field -= np.sqrt(np.maximum((eta * R) ** 2 - q, 0.0))

    damp = rho / np.sqrt(q + beam * beam)
    field *= np.exp(
        damp * (a1 * np.cos(angle) + b1 * np.sin(angle))
        + damp * damp * (a2 * np.cos(2 * angle) + b2 * np.sin(2 * angle))
    )
    field = gaussian_filter(field, beam / FWHM_TO_SIGMA * f, mode="constant")
    field = field.reshape(ny, f, nx, f).mean(axis=(1, 3))
    return field / max(float(field.max()), 1e-20)


def eligible(row, beam, cfg):
    """Select compact (`0.5 <= r/beam <= 2.0`) unconfirmed candidates above the weak SNR floor."""
    return (
        row.get("tier") != "result"
        and row.get("envelope_supported", False)
        and 0.5 * beam <= row.get("r", 0) <= 2 * beam
        and row.get("shell_snr", 0) >= cfg["weak_snr"]
    )


def compact_grade(row, cfg):
    """Grade projected 3D shell fits against filled-sphere, disk, and Gaussian-lobe holdout losses."""
    failures = []
    if row.get("compact_version") != VERSION:
        failures.append("compact_version")
    parameters = row.get("_compact_parameters", [])
    if len(parameters) != 10 or not np.isfinite(parameters).all():
        failures.append("invalid_compact_parameters")
    if row.get("compact_scale_at_bound", True):
        failures.append("compact_scale_at_bound")

    def minimum(key, cut):
        value = row.get(key)
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < cut
        ):
            failures.append(key)

    if not row.get("envelope_supported", False):
        failures.append("no_bright_envelope")
    if not row.get("wall_center_safe", False):
        failures.append("wall_geometry_not_remeasured")

    for key, cut in cfg["wall"]["weak"].items():
        minimum("wall_" + key, cut)
    for key in ("fraction", "inner_drop", "outer_drop"):
        minimum("original_wall_" + key, cfg["wall"]["weak"][key])

    minimum("shell_snr", cfg["weak_snr"])
    minimum("effective_arc_beams", cfg["high_arc_beams"])
    minimum("wall_retention", cfg["wall"]["high"]["retention"])
    minimum("wall_sagitta_beams", cfg["wall"]["high"]["sagitta_beams"])
    minimum("compact_inner_radius_beams", 0.5)
    minimum("compact_min_inner_radius_beams", 0.5)
    minimum("compact_positive_folds", 3)
    minimum("compact_cv_sphere_gain", cfg["full_ring"]["min_cv_disk_gain"])
    for name in ("disk", "blob"):
        minimum("compact_cv_" + name + "_gain", abs(cfg["high_flat_max"]))

    shift = row.get("background_center_shift", float("inf")) / max(
        1.0, row.get("wall_context_scatter", 1.0)
    )
    if not np.isfinite(shift) or abs(shift) > cfg["high_background_shift_max"]:
        failures.append("background_context_shift")

    for key in ("compact_center_spread_beams", "compact_radius_spread_beams"):
        value = row.get(key)
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value > 1.0
        ):
            failures.append(key)

    if row.get("compact_control_error"):
        failures.append("compact_control_error")

    return dict(
        tier="unconfirmed_result" if failures else "result",
        reason=(
            "compact_review:" + ",".join(failures)
            if failures
            else "beam_convolved_projected_shell_predictive_evidence"
        ),
        compact_validated=not failures,
        compact_failures=failures,
        precision_checked=True,
        precision_validated=not failures,
        precision_version=VERSION,
    )


def fit_compact(raw, b, s, emission, old, beam, power, cfg, envelopes, origin):
    """Fit a projected 3D shell and competing solid/blob models across 4 spatial folds."""
    rmax = min(32.0, 2.5 * beam)
    seed = dict(
        x=old["x"],
        y=old["y"],
        r=rmax,
        width=max(0.5, 0.2 * old["r"]),
        proposal_score=old.get("proposal_score", old["shell_snr"]),
        branch="compact_projected_shell",
    )
    local = LocalFit(raw, b, s, emission, seed, beam, power, cfg)
    xx, yy = local.xx, local.yy
    valid = local.valid
    vx = xx[valid]
    vy = yy[valid]
    X = local.B
    y = local.y

    clean = np.nan_to_num((local.raw - local.plane) / local.noise)
    rr = np.hypot(xx - seed["x"], yy - seed["y"])
    maxima = clean == maximum_filter(clean, size=max(3, round(beam)))
    ys, xs = np.nonzero(maxima & (rr > max(1.5 * old["r"], beam)) & (clean > 5) & valid)

    external = []
    for j in np.argsort(clean[ys, xs])[::-1]:
        pos = (float(xx[ys[j], xs[j]]), float(yy[ys[j], xs[j]]))
        if any(math.hypot(pos[0] - q[0], pos[1] - q[1]) < beam for q in external):
            continue
        external.append(pos)
        if len(external) == 2:
            break

    positions = [(seed["x"], seed["y"])] + external
    local.core = positions[0]
    local.external = external
    psfs = np.column_stack([local.psf(*p)[valid] for p in positions])
    local.sources = psfs
    local.Sp = psfs - local.Q @ (local.Q.T @ psfs)
    c0, _ = nnls(local.Sp, local.z, maxiter=500)
    error0 = local.z - local.Sp @ c0
    local.loss0 = float(error0 @ error0)

    delta = 0.65 * beam
    lo = np.array(
        [
            seed["x"] - delta,
            seed["y"] - delta,
            0.65 * beam,
            -0.34,
            -0.34,
            0.05,
            -0.6,
            -0.6,
            -0.35,
            -0.35,
        ]
    )
    hi = np.array(
        [
            seed["x"] + delta,
            seed["y"] + delta,
            rmax,
            0.34,
            0.34,
            0.95,
            0.6,
            0.6,
            0.35,
            0.35,
        ]
    )
    starts = [
        np.array(
            [
                seed["x"],
                seed["y"],
                np.clip(f * old["r"], lo[2] + 0.1, hi[2] - 0.1),
                0.0,
                0.0,
                0.65,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )
        for f in (1.2, 1.8)
    ]

    block = max(1, int(np.ceil(beam)))
    folds = ((vx // block + 2 * (vy // block)) % 4).astype(int)
    if any(np.sum(folds == k) < 8 or np.sum(folds != k) < 30 for k in range(4)):
        return None

    def solve(template, start, lower, upper, train):
        Q = np.linalg.qr(X[train], mode="reduced")[0]
        yp = y[train] - Q @ (Q.T @ y[train])

        def residual(p, details=False):
            t = template(p)
            T = np.column_stack((psfs, t[valid]))
            tt = T[train]
            coef, _ = nnls(tt - Q @ (Q.T @ tt), yp, maxiter=500)
            beta = np.linalg.lstsq(X[train], y[train] - tt @ coef, rcond=None)[0]
            error = y - X @ beta - T @ coef
            return (error, coef, t) if details else error[train]

        opt = least_squares(
            residual,
            np.clip(start, lower + 1e-7, upper - 1e-7),
            bounds=(lower, upper),
            max_nfev=45,
            ftol=2e-3,
            xtol=2e-3,
            gtol=2e-3,
            diff_step=np.full(len(start), 2e-3),
        )
        return opt.x, residual(opt.x, True)

    def physical(kind, train):
        trials = []
        for start in starts:
            if kind == "shell":
                template = lambda p: projected_template(xx, yy, p, beam)
                p, fit = solve(template, start, lo, hi, train)
            else:
                keep = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9])
                template = lambda p: projected_template(
                    xx, yy, np.insert(p, 5, 0.0), beam, kind
                )
                pp, fit = solve(template, start[keep], lo[keep], hi[keep], train)
                p = np.insert(pp, 5, 0.0)
            trials.append((float(fit[0][train] @ fit[0][train]), p, fit))
        _, p, fit = min(trials, key=lambda item: item[0])
        return p, fit

    def blobs(p):
        parts = []
        bsigma2 = (beam / FWHM_TO_SIGMA) ** 2
        for cx, cy, lx, ly, angle in np.reshape(p, (-1, 5)):
            dx = xx - cx
            dy = yy - cy
            ca = np.cos(angle)
            sa = np.sin(angle)
            sx2 = np.exp(2 * lx) + bsigma2
            sy2 = np.exp(2 * ly) + bsigma2
            parts.append(
                np.exp(
                    -0.5
                    * ((ca * dx + sa * dy) ** 2 / sx2 + (-sa * dx + ca * dy) ** 2 / sy2)
                )
            )
        return parts

    def blob_fit(count, train):
        Q = np.linalg.qr(X[train], mode="reduced")[0]
        yp = y[train] - Q @ (Q.T @ y[train])
        residual0 = y - X @ np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        allowed = np.where(train, residual0, -np.inf)
        first = int(np.argmax(allowed))
        second_allowed = np.where(
            np.hypot(vx - vx[first], vy - vy[first]) >= beam, allowed, -np.inf
        )
        second = (
            int(np.argmax(second_allowed))
            if np.isfinite(second_allowed).any()
            else first
        )
        start = np.array(
            [
                [
                    vx[j],
                    vy[j],
                    math.log(max(1.0, old["r"] / 2)),
                    math.log(max(1.0, old["r"] / 2)),
                    0.0,
                ]
                for j in (first, second)[:count]
            ]
        ).ravel()
        half = math.ceil(max(1.8 * rmax, rmax + 3 * beam))
        lower = np.tile(
            [
                seed["x"] - half,
                seed["y"] - half,
                math.log(0.25),
                math.log(0.25),
                -np.pi,
            ],
            count,
        )
        upper = np.tile(
            [
                seed["x"] + half,
                seed["y"] + half,
                math.log(2 * half),
                math.log(2 * half),
                np.pi,
            ],
            count,
        )

        def residual(p, all_pixels=False):
            T = np.column_stack([psfs] + [a[valid, None] for a in blobs(p)])
            tt = T[train]
            coef, _ = nnls(tt - Q @ (Q.T @ tt), yp, maxiter=500)
            beta = np.linalg.lstsq(X[train], y[train] - tt @ coef, rcond=None)[0]
            error = y - X @ beta - T @ coef
            return error if all_pixels else error[train]

        opt = least_squares(
            residual,
            np.clip(start, lower + 1e-7, upper - 1e-7),
            bounds=(lower, upper),
            max_nfev=45,
            ftol=2e-3,
            xtol=2e-3,
            gtol=2e-3,
        )
        return residual(opt.x, True)

    losses = {k: [] for k in ("shell", "sphere", "disk", "gaussian", "two_gaussians")}
    geometry = []
    for k in range(4):
        train = folds != k
        test = ~train
        for name in ("shell", "sphere", "disk"):
            p, (error, _, _) = physical(name, train)
            losses[name].append(float(error[test] @ error[test]))
            if name == "shell":
                geometry.append(p.tolist())
        for count, name in [(1, "gaussian"), (2, "two_gaussians")]:
            error = blob_fit(count, train)
            losses[name].append(float(error[test] @ error[test]))

    p, (error, coef, t) = physical("shell", np.ones(len(y), bool))

    # Locate the beam-convolved projected limb peak for transverse wall profiling
    radial = np.linspace(0, p[2], 240)
    grid_n = 2 * math.ceil(rmax + 3 * beam) + 1
    centre = grid_n // 2
    curve = projected_template(
        np.tile(np.arange(grid_n), (grid_n, 1)),
        np.tile(np.arange(grid_n)[:, None], (1, grid_n)),
        np.r_[centre, centre, p[2:6], 0.0, 0.0, 0.0, 0.0],
        beam,
    )
    profile = map_coordinates(
        curve, [np.full_like(radial, centre), centre + radial], order=1
    )
    peak = float(radial[int(np.argmax(profile))])
    if peak < 0.5 * beam:
        return None

    proxy = np.array(
        [p[0], p[1], peak, p[3], p[4], max(0.3, 0.5 * (p[2] - p[2] * p[5]))]
    )
    row = local.score(proxy, (float(error @ error), coef, error, t), ("full", 0.0, 0.0))
    if row is None:
        return None

    sums = {name: sum(values) for name, values in losses.items()}
    blob = min(("gaussian", "two_gaussians"), key=lambda k: sums[k])
    positive = sum(
        losses["shell"][k]
        < min(losses[n][k] for n in ("sphere", "disk", "gaussian", "two_gaussians"))
        for k in range(4)
    )
    geometry = np.asarray(geometry)
    spread = (
        max(
            float(np.hypot(a[0] - b[0], a[1] - b[1]))
            for a in geometry
            for b in geometry
        )
        / beam
    )

    row.update(
        confirmation_route=ROUTE,
        model_family="projected_volume_shell",
        compact_version=VERSION,
        compact_outer_radius_px=float(p[2]),
        compact_inner_radius_px=float(p[2] * p[5]),
        compact_inner_radius_beams=float(p[2] * p[5] / beam),
        compact_scale_at_bound=bool(
            p[2] <= lo[2] + 0.02 * beam or p[2] >= hi[2] - 0.02 * beam
        ),
        compact_min_inner_radius_beams=float(
            np.min(geometry[:, 2] * geometry[:, 5]) / beam
        ),
        compact_positive_folds=int(positive),
        compact_center_spread_beams=spread,
        compact_radius_spread_beams=float(np.ptp(geometry[:, 2]) / beam),
        compact_fold_losses=losses,
        compact_fold_geometry=geometry.tolist(),
        compact_cv_best_blob=blob,
        compact_cv_sphere_gain=1 - sums["shell"] / max(sums["sphere"], 1e-20),
        compact_cv_disk_gain=1 - sums["shell"] / max(sums["disk"], 1e-20),
        compact_cv_blob_gain=1 - sums["shell"] / max(sums[blob], 1e-20),
        compact_control_error="",
        _compact_parameters=p.tolist(),
        proposal_score=seed["proposal_score"],
        proposal_branch=seed["branch"],
    )
    row["envelope_supported"] = bool(
        envelopes.matches(row["x"] + origin[0], row["y"] + origin[1], row["r"], beam)
    )
    row.update(measure_wall(raw, row, beam))
    row.update(original_evidence(raw, row, beam))
    row.update(compact_grade(row, cfg))
    row["precision_cv_disk_gain"] = row["compact_cv_disk_gain"]
    row["precision_cv_blob_gain"] = row["compact_cv_blob_gain"]
    return row
