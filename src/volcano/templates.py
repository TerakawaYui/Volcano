"""Analytical beam-convolved ring, arc, and filled-disk templates.

Maps to Paper Equation 5: peak-normalized elliptical shell templates convolved
with the circularized Gaussian synthesized beam PSF.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

FWHM_TO_SIGMA = 2.354820045


def elliptical_radius(
    xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, e1: float, e2: float
) -> np.ndarray:
    """Evaluate the elliptical radial coordinate rho(x, y) around (cx, cy)."""
    dx = xx - cx
    dy = yy - cy
    return np.sqrt(
        np.maximum((1.0 + e1) * dx * dx + 2.0 * e2 * dx * dy + (1.0 - e1) * dy * dy, 0.0)
    )


def angular_support_mask(
    theta: np.ndarray, mode: str, phase: float, arc_angle: float
) -> np.ndarray:
    """Boolean mask of azimuths covered by ``mode`` ('full', 'arc', or 'bilateral')."""
    if mode == "arc":
        return np.mod(theta - phase, 2.0 * np.pi) <= arc_angle
    if mode == "bilateral":
        delta = np.abs(np.angle(np.exp(1j * (theta - phase))))
        return np.minimum(delta, np.pi - delta) <= arc_angle / 2.0
    return np.ones(theta.shape, dtype=bool)


def shell_template(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    e1: float,
    e2: float,
    width: float,
    beam: float,
    support: tuple[str, float, float] = ("full", 0.0, 0.0),
    modulation: tuple[float, float] | None = None,
) -> np.ndarray:
    """Beam-convolved elliptical Gaussian ring or arc template normalized to peak 1."""
    dx, dy = xx - cx, yy - cy
    rho = np.sqrt(
        np.maximum((1.0 + e1) * dx * dx + 2.0 * e2 * dx * dy + (1.0 - e1) * dy * dy, 0.0)
    )
    angle = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
    v = np.exp(-0.5 * ((rho - r) / width) ** 2)

    if modulation is not None:
        strength, mod_phase = modulation
        v *= 1.0 + strength * rho / np.sqrt(rho * rho + beam * beam) * np.cos(
            angle - mod_phase
        )

    mode, phase, length = support
    if mode == "arc":
        v *= np.mod(angle - phase, 2.0 * np.pi) <= length
    elif mode == "bilateral":
        delta = np.abs(np.angle(np.exp(1j * (angle - phase))))
        delta2 = np.abs(np.angle(np.exp(1j * (angle - phase - np.pi))))
        v *= np.minimum(delta, delta2) <= length / 2.0

    v = gaussian_filter(v, beam / FWHM_TO_SIGMA, mode="constant")
    return v / max(float(v.max()), 1e-20)


def disk_template(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    e1: float,
    e2: float,
    edge_width: float,
    beam: float,
    modulation: tuple[float, float] | None = None,
    mode: str = "constant",
) -> np.ndarray:
    """Beam-convolved filled elliptical disk competitor normalized to peak 1."""
    dx, dy = xx - cx, yy - cy
    rho = np.sqrt(
        np.maximum((1.0 + e1) * dx * dx + 2.0 * e2 * dx * dy + (1.0 - e1) * dy * dy, 0.0)
    )
    t = 1.0 / (1.0 + np.exp(np.clip((rho - r) / edge_width, -80.0, 80.0)))
    if modulation is not None:
        strength, mod_phase = modulation
        t *= 1.0 + strength * rho / np.sqrt(rho * rho + beam * beam) * np.cos(
            np.arctan2(dy, dx) - mod_phase
        )
    t = gaussian_filter(t, beam / FWHM_TO_SIGMA, mode=mode)
    return t / max(float(t.max()), 1e-20)
