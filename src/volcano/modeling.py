"""Stage 2: Joint pixel-level forward modeling of background, point sources, and shell.

Maps to Paper Section 2.2 Stage 2 (Equations 4–5):
  I(x, y) = B_loc(x, y) + sum_k c_k G_b(x-x_k, y-y_k) + a T_psi(x, y) + eps(x, y)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.optimize import least_squares, nnls

from volcano.background import fit_local_background, spectral_variance
from volcano.templates import (
    FWHM_TO_SIGMA,
    angular_support_mask,
    disk_template,
    shell_template,
)


class LocalFit:
    """Joint local model for planar background, compact point sources, and shell geometry."""

    def __init__(
        self,
        raw: np.ndarray,
        smap: np.ndarray,
        emission: np.ndarray,
        seed: dict,
        beam: float,
        power: np.ndarray,
        det_cfg: dict,
    ):
        self.seed = seed
        self.beam = beam
        self.det_cfg = det_cfg
        self.power = power
        self.shape = (512, 512)

        r = seed["r"]
        cx, cy = seed["x"], seed["y"]
        plane, self.noise, self.bginfo = fit_local_background(
            raw, smap, emission, cx, cy, r, beam
        )

        half = int(math.ceil(max(1.8 * r, r + 3.0 * beam)))
        self.x0 = max(0, round(cx) - half)
        self.y0 = max(0, round(cy) - half)
        x1 = min(raw.shape[1], round(cx) + half + 1)
        y1 = min(raw.shape[0], round(cy) + half + 1)

        self.raw = raw[self.y0 : y1, self.x0 : x1].astype(float)
        self.plane = plane[self.y0 : y1, self.x0 : x1]
        yy, xx = np.indices(self.raw.shape)
        self.xx = xx + self.x0
        self.yy = yy + self.y0
        self.valid = np.isfinite(self.raw) & (
            np.hypot(self.xx - cx, self.yy - cy) <= half
        )

        # Orthogonalize against local constant + linear gradient background
        self.B = np.column_stack(
            (
                np.ones(self.valid.sum()),
                (self.xx[self.valid] - cx) / half,
                (self.yy[self.valid] - cy) / half,
            )
        )
        self.Q = np.linalg.qr(self.B, mode="reduced")[0]
        self.y = (self.raw[self.valid] - self.plane[self.valid]) / self.noise
        self.z = self.y - self.Q @ (self.Q.T @ self.y)

        # Identify up to 1 central + 2 bright exterior compact PSF sources
        clean = np.nan_to_num((self.raw - self.plane) / self.noise)
        maxima = clean == maximum_filter(clean, size=max(3, round(beam)))
        radius = np.hypot(self.xx - cx, self.yy - cy)
        possible = np.where(
            maxima & (radius < max(0.35 * r, 0.6 * beam)) & (clean > 4.0),
            clean,
            -np.inf,
        )
        if np.isfinite(possible).any():
            idx = np.unravel_index(np.argmax(possible), possible.shape)
            self.core = (float(self.xx[idx]), float(self.yy[idx]))
        else:
            self.core = (cx, cy)

        self.external: list[tuple[float, float]] = []
        allowed = maxima & (radius > 1.4 * r + beam) & (clean > 5.0)
        ys, xs = np.nonzero(allowed)
        for j in np.argsort(clean[ys, xs])[-2:][::-1]:
            self.external.append(
                (float(self.xx[ys[j], xs[j]]), float(self.yy[ys[j], xs[j]]))
            )

        self.source_arrays = [self.psf(*pos) for pos in [self.core] + self.external]
        self.sources = np.column_stack([a[self.valid] for a in self.source_arrays])
        self.Sp = self.sources - self.Q @ (self.Q.T @ self.sources)
        self.c0, _ = nnls(self.Sp, self.z, maxiter=150)
        self.null_residual = self.z - self.Sp @ self.c0
        self.loss0 = float(self.null_residual @ self.null_residual)

    def psf(self, cx: float, cy: float) -> np.ndarray:
        return np.exp(
            -0.5
            * ((self.xx - cx) ** 2 + (self.yy - cy) ** 2)
            / (self.beam / FWHM_TO_SIGMA) ** 2
        )

    def evaluate(
        self,
        p: np.ndarray | list[float],
        support: tuple[str, float, float] = ("full", 0.0, 0.0),
        flat: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        cx, cy, r, e1, e2, width = p
        if flat:
            t = disk_template(
                self.xx, self.yy, cx, cy, r, e1, e2, 0.3, self.beam, mode="reflect"
            )
        else:
            t = shell_template(
                self.xx, self.yy, cx, cy, r, e1, e2, width, self.beam, support
            )

        v = t[self.valid]
        tp = v - self.Q @ (self.Q.T @ v)
        S = np.column_stack((self.Sp, tp))
        coef, _ = nnls(S, self.z, maxiter=150)
        res = self.z - S @ coef
        return float(res @ res), coef, res, t

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.seed
        r = s["r"]
        max_r_px = float(self.det_cfg.get("max_radius_px", 34.0))
        delta = max(0.65 * self.beam, 0.18 * r)
        lo = [s["x"] - delta, s["y"] - delta, max(2.35, 0.5 * r), -0.34, -0.34, 0.3]
        hi = [
            s["x"] + delta,
            s["y"] + delta,
            min(max_r_px, 1.65 * r),
            0.34,
            0.34,
            max(1.0, min(0.5 * r, 2.2 * self.beam)),
        ]
        return np.array(lo), np.array(hi)

    def optimize(
        self,
        p: np.ndarray | list[float],
        support: tuple[str, float, float] = ("full", 0.0, 0.0),
        flat: bool = False,
        nfev: int | None = None,
    ) -> tuple[np.ndarray, tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        lo, hi = self.bounds()
        p = np.clip(p, lo + 1e-9, hi - 1e-9)
        result = least_squares(
            lambda v: self.evaluate(v, support, flat)[2],
            p,
            bounds=(lo, hi),
            max_nfev=nfev or self.det_cfg["geometry_nfev"],
            diff_step=np.array([1e-4, 1e-4, 2e-3, 2e-3, 2e-3, 2e-3]),
            ftol=2e-3,
            xtol=2e-3,
            gtol=2e-3,
        )
        return result.x, self.evaluate(result.x, support, flat)

    def summarize_fit(
        self,
        p: np.ndarray | list[float],
        fit: tuple[float, np.ndarray, np.ndarray, np.ndarray],
        support: tuple[str, float, float],
    ) -> dict | None:
        """Compute conditional shell SNR under empirical PSD and package fit metrics."""
        loss, coef, _, t = fit
        active = coef[:-1] > max(1e-10, float(np.max(coef)) * 1e-7)
        nuisance = np.column_stack((self.B, self.sources[:, active]))
        tv = t[self.valid]
        u = tv - nuisance @ np.linalg.lstsq(nuisance, tv, rcond=None)[0]
        norm = float(u @ u)
        if norm < 1e-9:
            return None

        h = np.zeros(t.shape)
        h[self.valid] = u / norm
        variance = spectral_variance(h, self.power, self.shape)
        sigma = math.sqrt(max(variance, 1e-20))
        snr = float(coef[-1] / sigma)

        beta = np.linalg.lstsq(
            self.B, self.y - self.sources @ coef[:-1] - tv * coef[-1], rcond=None
        )[0]
        field = self.raw - self.plane
        background = np.zeros(t.shape)
        background[self.valid] = self.B @ beta * self.noise
        core = np.zeros(t.shape)
        core[self.valid] = self.sources @ coef[:-1] * self.noise
        retained = field - background - core

        cx, cy, r, e1, e2, width = p
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        rad = r / np.sqrt(1.0 + e1 * np.cos(2.0 * theta) + e2 * np.sin(2.0 * theta))
        mode, phase, length = support
        select = angular_support_mask(theta, mode, phase, length)

        at = map_coordinates(
            retained,
            [cy - self.y0 + rad * np.sin(theta), cx - self.x0 + rad * np.cos(theta)],
            order=1,
        )
        rawwall = map_coordinates(
            field - background,
            [cy - self.y0 + rad * np.sin(theta), cx - self.x0 + rad * np.cos(theta)],
            order=1,
        )
        observed = select & np.isfinite(at)
        angular_weights = np.where(
            observed, np.maximum(np.nan_to_num(at / self.noise, nan=0.0), 0.0), 0.0
        )
        participation = float(
            angular_weights.sum() ** 2
            / max(float(angular_weights @ angular_weights), 1e-20)
        )
        effective_beams = float(
            2.0 * np.pi * np.mean(rad) / self.beam * participation / len(theta)
        )

        e = math.hypot(e1, e2)
        major = r / math.sqrt(1.0 - e)
        minor = r / math.sqrt(1.0 + e)

        return dict(
            x=float(cx),
            y=float(cy),
            r=float(r),
            beam_fwhm_px=float(self.beam),
            radius_beams=float(r / self.beam),
            major=float(major),
            minor=float(minor),
            q=float(minor / major),
            width=float(width),
            e1=float(e1),
            e2=float(e2),
            support_mode=mode,
            phase=float(phase),
            arc_angle=float(length),
            coverage=(
                1.0
                if mode == "full"
                else float(length / (2.0 * np.pi) * (2 if mode == "bilateral" else 1))
            ),
            shell_snr=snr,
            shell_amplitude=float(coef[-1] * self.noise),
            amplitude_error=float(sigma * self.noise),
            noise=float(self.noise),
            wall_excess=(
                float(np.median(rawwall[select & np.isfinite(rawwall)]) / self.noise)
                if np.any(select & np.isfinite(rawwall))
                else float("nan")
            ),
            joint_residual_wall=(
                float(np.median(at[observed]) / self.noise)
                if observed.any()
                else float("nan")
            ),
            angular_participation=participation,
            effective_arc_beams=effective_beams,
            source_count=len(self.external),
            central_amplitude=float(coef[0] * self.noise),
            loss_base=self.loss0,
            loss_shell=loss,
            variance_factor=float(variance / np.sum(h * h)),
            background_center_shift=float(beta[0]),
            **self.bginfo,
            _parameters=list(map(float, p)),
            _coefficients=coef.tolist(),
            _origin=[self.x0, self.y0],
            _model_shape=list(t.shape),
            _seed=self.seed,
            _source_positions=[list(self.core)] + [list(pos) for pos in self.external],
            _joint_background_beta=beta.tolist(),
        )

    def clump_loss(self) -> float:
        """Fit up to three point-like clumps to test discrete-knot mimicry."""
        clean = np.nan_to_num((self.raw - self.plane) / self.noise)
        maxima = clean == maximum_filter(clean, size=max(3, round(0.8 * self.beam)))
        rr = np.hypot(self.xx - self.seed["x"], self.yy - self.seed["y"])
        allowed = (
            maxima & (rr < max(1.4 * self.seed["r"], 2.0 * self.beam)) & (clean > 2.5)
        )
        yy, xx = np.nonzero(allowed)

        points: list[tuple[float, float]] = []
        for j in np.argsort(clean[yy, xx])[::-1]:
            pt = (float(self.xx[yy[j], xx[j]]), float(self.yy[yy[j], xx[j]]))
            if math.hypot(pt[0] - self.core[0], pt[1] - self.core[1]) < 0.6 * self.beam:
                continue
            if any(
                math.hypot(pt[0] - q[0], pt[1] - q[1]) < 0.8 * self.beam for q in points
            ):
                continue
            points.append(pt)
            if len(points) >= 3:
                break
        if not points:
            return self.loss0

        def residual(v):
            vals = np.column_stack(
                [
                    self.psf(v[2 * i], v[2 * i + 1])[self.valid]
                    for i in range(len(points))
                ]
            )
            vals = vals - self.Q @ (self.Q.T @ vals)
            design = np.column_stack((self.Sp, vals))
            coef, _ = nnls(design, self.z, maxiter=150)
            return self.z - design @ coef

        p0 = np.asarray(points).ravel()
        delta = 0.6 * self.beam
        result = least_squares(
            residual,
            p0,
            bounds=(p0 - delta, p0 + delta),
            max_nfev=12,
            ftol=0.003,
            xtol=0.003,
        )
        res = residual(result.x)
        return float(res @ res)


def fit_ring_modes(
    raw: np.ndarray,
    smap: np.ndarray,
    emission: np.ndarray,
    seed: dict,
    beam: float,
    power: np.ndarray,
    det_cfg: dict,
) -> dict | None:
    """Optimize closed, single-arc, and bilateral-arc models for a candidate seed."""
    local = LocalFit(raw, smap, emission, seed, beam, power, det_cfg)
    p = np.array([seed["x"], seed["y"], seed["r"], 0.0, 0.0, seed["width"]])
    p, fit = local.optimize(p)
    full = local.summarize_fit(p, fit, ("full", 0.0, 0.0))
    if full is None:
        return None

    trials = [(full, p, fit, ("full", 0.0, 0.0))]
    for length in (2 * np.pi / 3, np.pi, 4 * np.pi / 3, 5 * np.pi / 3):
        for phase in np.arange(0, 2 * np.pi, np.pi / 4):
            support = ("arc", float(phase), float(length))
            f = local.evaluate(p, support)
            summary = local.summarize_fit(p, f, support)
            if summary:
                trials.append((summary, p, f, support))

    for length in (np.pi / 3, np.pi / 2, 2 * np.pi / 3):
        for phase in np.arange(0, np.pi, np.pi / 4):
            support = ("bilateral", float(phase), float(length))
            f = local.evaluate(p, support)
            summary = local.summarize_fit(p, f, support)
            if summary:
                trials.append((summary, p, f, support))

    best = max(trials, key=lambda t: t[0]["shell_snr"])
    if best[3][0] != "full":
        pp, ff = local.optimize(best[1], best[3], nfev=det_cfg["arc_nfev"])
        rr = local.summarize_fit(pp, ff, best[3])
        if rr and rr["shell_snr"] > best[0]["shell_snr"]:
            best = (rr, pp, ff, best[3])

    result, p, _, _ = best
    _, flatfit = local.optimize(p, flat=True, nfev=14)
    clump = local.clump_loss()
    improvement = max(local.loss0 - result["loss_shell"], 1.0)
    result.update(
        delta_flat=float(flatfit[0] - result["loss_shell"]),
        delta_clump=float(clump - result["loss_shell"]),
        flat_advantage=float(
            (result["loss_shell"] - flatfit[0]) / max(flatfit[0], 1.0)
        ),
        flat_advantage_legacy=float((result["loss_shell"] - flatfit[0]) / improvement),
        clump_advantage=float((result["loss_shell"] - clump) / improvement),
        proposal_score=seed["proposal_score"],
        proposal_branch=seed["branch"],
        full_circle_snr=full["shell_snr"],
    )

    fp = np.asarray(full["_parameters"])
    _, ff = local.optimize(fp, flat=True, nfev=14)
    gain = max(local.loss0 - full["loss_shell"], 1.0)
    full.update(
        flat_advantage=float((full["loss_shell"] - ff[0]) / max(ff[0], 1.0)),
        flat_advantage_legacy=float((full["loss_shell"] - ff[0]) / gain),
        clump_advantage=float((full["loss_shell"] - clump) / gain),
        proposal_score=seed["proposal_score"],
        proposal_branch=seed["branch"],
        full_circle_snr=full["shell_snr"],
    )
    result["_full_fit"] = dict(full)
    return result


def fit_modulated_ring(
    raw: np.ndarray,
    smap: np.ndarray,
    emission: np.ndarray,
    seed: dict,
    beam: float,
    power: np.ndarray,
    det_cfg: dict,
    mod_cfg: dict,
    initial: list[float] | np.ndarray,
) -> dict | None:
    """Fit an m = 1 azimuthally modulated closed ring vs. filled disk under 4-fold CV."""
    local = LocalFit(raw, smap, emission, seed, beam, power, det_cfg)
    clump_loss = local.clump_loss()
    local.sources = np.empty((len(local.y), 0))
    local.Sp = local.sources
    local.loss0 = float(local.z @ local.z)

    X, y = local.B, local.y
    valid = local.valid

    lo, hi = local.bounds()
    lo = np.r_[lo, 0.0, -np.pi]
    hi = np.r_[hi, 0.95, np.pi]
    start = np.r_[initial, 0.3, 0.0]

    block = max(1, int(np.ceil(beam)))
    folds = ((local.xx[valid] // block + 2 * (local.yy[valid] // block)) % 4).astype(
        int
    )

    def template(p, disk: bool):
        if not disk:
            return shell_template(local.xx, local.yy, *p[:6], beam, modulation=p[6:])
        return disk_template(
            local.xx, local.yy, *p[:6], beam, modulation=(p[6], p[7]), mode="constant"
        )

    def fit(disk: bool, training: np.ndarray):
        Q = np.linalg.qr(X[training], mode="reduced")[0]
        yp = y[training] - Q @ (Q.T @ y[training])

        def solve(p, details: bool = False):
            t = template(p, disk)
            v = t[valid]
            vt = v[training]
            vp = vt - Q @ (Q.T @ vt)
            amplitude = max(0.0, float(vp @ yp) / max(float(vp @ vp), 1e-20))
            beta = np.linalg.lstsq(
                X[training], y[training] - amplitude * vt, rcond=None
            )[0]
            residual = y - X @ beta - amplitude * v
            return (residual, amplitude, beta, t) if details else residual[training]

        opt = least_squares(
            solve,
            np.clip(start, lo + 1e-8, hi - 1e-8),
            bounds=(lo, hi),
            max_nfev=45,
            ftol=2e-3,
            xtol=2e-3,
            gtol=2e-3,
        )
        return opt.x, solve(opt.x, True)

    training = np.ones(len(y), dtype=bool)
    p, (res, amplitude, _, t) = fit(False, training)
    _, (diskres, _, _, _) = fit(True, training)

    heldout = []
    for disk in (False, True):
        total = 0.0
        for k in range(4):
            _, (error, _, _, _) = fit(disk, folds != k)
            total += float(error[folds == k] @ error[folds == k])
        heldout.append(total)

    gain = 1.0 - heldout[0] / max(heldout[1], 1e-20)
    if not np.isfinite(gain) or gain < mod_cfg["min_cv_disk_gain"]:
        return None

    loss = float(res @ res)
    row = local.summarize_fit(p[:6], (loss, np.array([amplitude]), res, t), ("full", 0.0, 0.0))
    if row is None:
        return None

    improvement = max(local.loss0 - loss, 1.0)
    row.update(
        angular_modulation=float(p[6]),
        angular_phase=float(p[7]),
        model_family="modulated_full_ring",
        cv_ring_sse=heldout[0],
        cv_disk_sse=heldout[1],
        cv_disk_gain=gain,
        flat_advantage=float(
            (loss - diskres @ diskres) / max(float(diskres @ diskres), 1.0)
        ),
        flat_advantage_legacy=float((loss - diskres @ diskres) / improvement),
        clump_advantage=float((loss - clump_loss) / improvement),
        central_amplitude=0.0,
        source_count=0,
        _source_positions=[],
        proposal_score=seed["proposal_score"],
        proposal_branch=seed["branch"],
        full_circle_snr=row["shell_snr"],
    )
    return row
