"""Two-pass background estimation, local planar fitting, and 2D noise PSD.

Maps to Paper Equation 2 (standardized intensity map Z) and empirical 2D
correlated-noise power spectral density P(k).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import fft
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates


def robust_sigma(values: np.ndarray) -> float:
    """MAD-based scale estimate with a 15% standard-deviation floor."""
    arr = np.asarray(values)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        return float("nan")
    mad_sigma = 1.4826022185 * np.median(np.abs(arr - np.median(arr)))
    return float(max(mad_sigma, 0.15 * np.std(arr), 1e-30))


def clipped_stats(values: np.ndarray) -> tuple[float, float]:
    """Iterative 3-sigma clipped median and robust scale estimate."""
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    if v.size < 10:
        return float("nan"), float("nan")
    for _ in range(5):
        med = float(np.median(v))
        sig = robust_sigma(v)
        keep = np.abs(v - med) < 3.0 * sig
        if keep.all() or keep.sum() < 30:
            break
        v = v[keep]
    return float(np.median(v)), robust_sigma(v)


def estimate_background(
    raw: np.ndarray, beam: float, mesh: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass coarse-mesh diffuse background B(x,y), noise s(x,y), and Z(x,y)."""
    n, m = raw.shape
    ny = math.ceil(n / mesh)
    nx = math.ceil(m / mesh)

    bm = np.zeros((ny, nx))
    sm = np.zeros_like(bm)
    for iy in range(ny):
        for ix in range(nx):
            bm[iy, ix], sm[iy, ix] = clipped_stats(
                raw[
                    iy * mesh : min(n, (iy + 1) * mesh),
                    ix * mesh : min(m, (ix + 1) * mesh),
                ]
            )

    grid_good = np.isfinite(bm) & np.isfinite(sm) & (sm > 0)
    if not grid_good.any():
        raise ValueError("No usable background mesh cells in window")
    if not grid_good.all():
        nearest = distance_transform_edt(
            ~grid_good, return_distances=False, return_indices=True
        )
        bm = bm[tuple(nearest)]
        sm = sm[tuple(nearest)]

    yy, xx = np.indices(raw.shape)
    coords = [(yy + 0.5) / mesh - 0.5, (xx + 0.5) / mesh - 0.5]
    b = map_coordinates(bm, coords, order=1, mode="nearest")
    s = map_coordinates(sm, coords, order=1, mode="nearest")

    valid = np.isfinite(raw)
    z = np.where(valid, (raw - b) / s, 0.0)
    dilate_iters = max(1, round(0.6 * beam))
    emission = binary_dilation((z > 3.8) | (~valid), iterations=dilate_iters)
    good = valid & ~emission & (np.abs(z) < 4.0)

    # Pass 2: re-estimate mesh cells after masking bright emission
    for iy in range(ny):
        for ix in range(nx):
            sl = (
                slice(iy * mesh, min(n, (iy + 1) * mesh)),
                slice(ix * mesh, min(m, (ix + 1) * mesh)),
            )
            values = raw[sl][good[sl]]
            if len(values) >= 80:
                bm[iy, ix], sm[iy, ix] = clipped_stats(values)

    b = map_coordinates(bm, coords, order=1, mode="nearest")
    s = map_coordinates(sm, coords, order=1, mode="nearest")
    z = np.where(valid, (raw - b) / s, 0.0)
    emission = binary_dilation((z > 3.8) | (~valid), iterations=dilate_iters)
    good = valid & ~emission & (np.abs(z) < 4.0)
    return b, s, z, emission, good


def estimate_noise_psd(
    z: np.ndarray,
    good_mask: np.ndarray,
    beam: float,
    shape: tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Estimate stationary 2D noise power spectral density P(k) from tapered ACF."""
    lag = int(math.ceil(4.0 * beam))
    field = np.where(good_mask, z - np.median(z[good_mask]), 0.0)
    pad_shape = (2 * z.shape[0] - 1, 2 * z.shape[1] - 1)

    mask_fft = fft.rfftn(good_mask.astype(float), s=pad_shape)
    den = fft.irfftn(mask_fft * np.conj(mask_fft), s=pad_shape)
    num = fft.irfftn(np.abs(fft.rfftn(field, s=pad_shape)) ** 2, s=pad_shape)

    offsets = np.arange(-lag, lag + 1)
    acf = num[np.ix_(offsets % den.shape[0], offsets % den.shape[1])] / np.maximum(
        den[np.ix_(offsets % den.shape[0], offsets % den.shape[1])], 1.0
    )
    acf = acf / max(acf[lag, lag], 1e-20)
    taper = 1.0 - np.abs(offsets) / (lag + 1)
    acf *= taper[:, None] * taper[None, :]

    arr = np.zeros(shape)
    arr[np.ix_(offsets % shape[0], offsets % shape[1])] = acf
    power = fft.rfftn(arr).real

    positive = power[power > 0]
    floor = 0.04 * np.median(positive) if positive.size else 1e-8
    power = np.maximum(power, max(floor, 1e-8))

    weights = np.full(power.shape[1], 2.0)
    weights[0] = weights[-1] = 1.0
    power /= np.sum(power * weights[None, :]) / np.prod(shape)
    return power.astype(np.float32)


def kernel_fft(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad and center-roll ``kernel`` onto ``shape`` and compute its 2D rFFT."""
    h = np.zeros(shape, np.float32)
    h[: kernel.shape[0], : kernel.shape[1]] = kernel
    h = np.roll(h, (-(kernel.shape[0] // 2), -(kernel.shape[1] // 2)), axis=(0, 1))
    return fft.rfftn(h)


def spectral_variance(
    kernel: np.ndarray, power: np.ndarray, shape: tuple[int, int]
) -> float:
    """Compute correlated-noise variance sigma_h^2 = (1/N) sum |H(k)|^2 P(k)."""
    H = kernel_fft(kernel, shape)
    weights = np.full(power.shape[1], 2.0)
    weights[0] = weights[-1] = 1.0
    return float(np.sum(np.abs(H) ** 2 * power * weights[None, :]) / np.prod(shape))


def fit_local_background(
    raw: np.ndarray,
    smap: np.ndarray,
    emission: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    beam: float,
) -> tuple[np.ndarray, float, dict]:
    """Huber-reweighted planar background fit on an emission-masked outer annulus."""
    yy, xx = np.indices(raw.shape)
    dx, dy = xx - cx, yy - cy
    rr = np.hypot(dx, dy)
    r0 = max(1.5 * r, r + 1.5 * beam)
    r1 = max(3.5 * r, r + 7.0 * beam)

    valid = np.isfinite(raw)
    mask = valid & (rr >= r0) & (rr <= r1) & ~emission
    fallback = False
    if mask.sum() < 80:
        mask = valid & (rr >= r0) & (rr <= r1)
        fallback = True

    X = np.column_stack((np.ones(mask.sum()), dx[mask] / r1, dy[mask] / r1))
    values = raw[mask].astype(float)
    beta = np.linalg.lstsq(X, values, rcond=None)[0]
    for _ in range(5):
        err = values - X @ beta
        scale = robust_sigma(err)
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(err), 1e-30))
        beta = np.linalg.lstsq(
            X * np.sqrt(weights[:, None]), values * np.sqrt(weights), rcond=None
        )[0]

    plane = beta[0] + beta[1] * dx / r1 + beta[2] * dy / r1
    noise = max(robust_sigma((raw - plane)[mask]), 0.7 * float(np.median(smap[mask])))
    info = dict(
        background_pixels=int(mask.sum()),
        background_fallback=fallback,
        background_inner=r0,
        background_outer=r1,
        _outside_background_beta=beta.tolist(),
        background_masked_fraction=float(
            1.0 - mask.sum() / max(1, np.sum(valid & (rr >= r0) & (rr <= r1)))
        ),
    )
    return plane, noise, info
