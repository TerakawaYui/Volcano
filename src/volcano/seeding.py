"""Stage 1: Multi-threshold envelope scanning and harmonic matched-filter seeding.

Maps to Paper Section 2.2 Stage 1 (Equation 3):
  1A. Extract coherent outer emission envelopes across overlapping tiles.
  1B. Convolve Z(x, y) with orthogonalized m = 0, 1, 2 beam-convolved ring/arc
      kernels, normalize by correlated noise variance, and rank fitting seeds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import numpy as np
from scipy import fft
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    label,
    maximum_filter,
)
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu, threshold_triangle
from skimage.measure import regionprops

from volcano.background import kernel_fft
from volcano.io import normalize_tile
from volcano.templates import FWHM_TO_SIGMA, shell_template


# ---------------------------------------------------------------------------
# Stage 1A: Multi-threshold emission envelope extraction
# ---------------------------------------------------------------------------
@dataclass
class EnvelopeCandidate:
    center_x: float
    center_y: float
    radius_px: float
    area_px: int
    solidity: float
    eccentricity: float
    contrast: float
    threshold: float
    scale: float
    score: float
    rank: int = 0
    gal_lon_deg: float = math.nan
    gal_lat_deg: float = math.nan
    radius_arcmin: float = math.nan

    def row(self) -> dict:
        return asdict(self)


class EnvelopeIndex:
    """Spatial KD-tree index over candidate bright emission envelopes."""

    def __init__(self, rows: list[dict]):
        self.centres = np.asarray(
            [[float(r["center_x"]), float(r["center_y"])] for r in rows], dtype=float
        ).reshape(-1, 2)
        self.radii = np.asarray([float(r["radius_px"]) for r in rows], dtype=float)
        self.tree = cKDTree(self.centres) if len(self.centres) else None

    def matches(
        self,
        x: float,
        y: float,
        radius: float,
        beam: float,
        eta: float = 0.45,
        low: float = 0.35,
        high: float = 1.8,
    ) -> bool:
        if self.tree is None:
            return False
        nearby = self.tree.query_ball_point([x, y], max(beam, eta * radius))
        return any(
            low <= radius / self.radii[i] <= high
            and math.hypot(x - self.centres[i, 0], y - self.centres[i, 1])
            <= max(beam, eta * min(radius, self.radii[i]))
            for i in nearby
        )


def tile_starts(length: int, size: int, overlap: int) -> list[int]:
    """Compute overlapping tile origin offsets covering ``[0, length)``."""
    last = max(0, length - size)
    values = list(range(0, last + 1, size - overlap))
    if not values or values[-1] != last:
        values.append(last)
    return values


def scan_envelope_tile(
    raw: np.ndarray, x0: int, y0: int, env_cfg: dict
) -> list[EnvelopeCandidate]:
    """Extract hole-filled connected emission envelopes across adaptive thresholds."""
    normalized = normalize_tile(raw)
    if normalized is None:
        return []

    found: list[EnvelopeCandidate] = []
    scales = (
        (env_cfg["proposal_sigma"], 0),
        (env_cfg["fragment_sigma"], env_cfg["fragment_closing_px"]),
    )

    for sigma, closing in scales:
        smooth = gaussian_filter(normalized, sigma)
        finite = smooth[np.isfinite(smooth)]
        try:
            lower = min(
                float(threshold_triangle(finite)), float(threshold_otsu(finite))
            )
        except ValueError:
            lower = float(np.percentile(finite, 65))
        lower = float(np.clip(lower, 0.08, env_cfg["threshold_upper"] - 0.03))

        for threshold in np.linspace(
            lower, env_cfg["threshold_upper"], env_cfg["threshold_levels"]
        ):
            mask = smooth >= threshold
            if closing:
                mask = binary_closing(mask, iterations=closing)

            labels, _ = label(mask)
            for prop in regionprops(labels):
                if not env_cfg["area_min"] <= prop.area <= env_cfg["area_max"]:
                    continue

                y0b, x0b, y1b, x1b = prop.bbox
                if y0b == 0 or x0b == 0 or y1b == raw.shape[0] or x1b == raw.shape[1]:
                    continue

                filled = binary_fill_holes(prop.image)
                area = int(filled.sum())
                radius = math.sqrt(area / math.pi)
                if not env_cfg["radius_min"] <= radius <= env_cfg["radius_max"]:
                    continue

                shape = regionprops(filled.astype(np.uint8))[0]
                if (
                    shape.solidity < env_cfg["min_solidity"]
                    or shape.eccentricity > env_cfg["max_eccentricity"]
                ):
                    continue

                inside = smooth[y0b:y1b, x0b:x1b][prop.image]
                contrast = float(np.median(inside) - np.median(smooth))
                if contrast < env_cfg["min_contrast"]:
                    continue

                cy, cx = shape.centroid
                cx += x0b + x0
                cy += y0b + y0
                score = (
                    0.4 * min(contrast / 0.3, 2.0)
                    + 0.35 * shape.solidity
                    + 0.25 * (1.0 - shape.eccentricity)
                )
                found.append(
                    EnvelopeCandidate(
                        float(cx),
                        float(cy),
                        radius,
                        area,
                        float(shape.solidity),
                        float(shape.eccentricity),
                        contrast,
                        float(threshold),
                        float(sigma),
                        float(score),
                    )
                )
    return found


def deduplicate_envelopes(
    found: list[EnvelopeCandidate], env_cfg: dict
) -> list[EnvelopeCandidate]:
    """Merge concentric envelopes of comparable scale using a 2D spatial grid."""
    cell = max(16.0, float(env_cfg["radius_max"]))
    grid: dict[tuple[int, int], list[int]] = {}
    kept: list[EnvelopeCandidate] = []

    for c in sorted(found, key=lambda item: item.score, reverse=True):
        gx, gy = int(c.center_x // cell), int(c.center_y // cell)
        duplicate = False
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                for i in grid.get((gx + dx, gy + dy), ()):
                    k = kept[i]
                    ratio = max(c.radius_px, k.radius_px) / min(
                        c.radius_px, k.radius_px
                    )
                    distance = math.hypot(
                        c.center_x - k.center_x, c.center_y - k.center_y
                    )
                    if ratio <= env_cfg["dedup_radius_ratio"] and distance <= env_cfg[
                        "dedup_center_factor"
                    ] * min(c.radius_px, k.radius_px):
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                break

        if not duplicate:
            grid.setdefault((gx, gy), []).append(len(kept))
            kept.append(c)
    return kept


# ---------------------------------------------------------------------------
# Stage 1B: Orthogonalized harmonic FFT filter bank & seed proposals
# ---------------------------------------------------------------------------
@lru_cache(maxsize=3)
def harmonic_filter_bank(
    beam_key: float, radii_key: tuple[float, ...], shape: tuple[int, int]
) -> list[tuple[float, float, list[tuple[np.ndarray, np.ndarray]]]]:
    """Build m = 0, 1, 2 FFT ring/arc kernels orthogonal to planes and central PSFs."""
    beam = float(beam_key)
    items = []
    for r in radii_key:
        half = int(math.ceil(max(1.8 * r, r + 3.0 * beam)))
        yy, xx = np.indices((2 * half + 1, 2 * half + 1))
        xx = xx - half
        yy = yy - half
        rr = np.hypot(xx, yy)
        angle = np.arctan2(yy, xx)
        region = rr <= half

        core = np.exp(-0.5 * (rr / (beam / FWHM_TO_SIGMA)) ** 2)
        B = np.column_stack(
            (np.ones(region.sum()), xx[region] / half, yy[region] / half, core[region])
        )
        Q = np.linalg.qr(B, mode="reduced")[0]

        for width in (max(0.5, 0.12 * r), max(0.9, 0.32 * r)):
            base = shell_template(xx, yy, 0.0, 0.0, r, 0.0, 0.0, width, beam)
            specs = []
            for harmonic in (
                np.ones_like(xx),
                np.cos(angle),
                np.sin(angle),
                np.cos(2.0 * angle),
                np.sin(2.0 * angle),
            ):
                v = (base * harmonic)[region]
                v = v - Q @ (Q.T @ v)
                h = np.zeros_like(base)
                h[region] = v
                H = kernel_fft(h, shape)
                specs.append((H, np.abs(H) ** 2))
            items.append((r, width, specs))
    return items


def propose_seeds(
    raw: np.ndarray,
    z: np.ndarray,
    beam: float,
    power: np.ndarray,
    det_cfg: dict,
) -> list[dict]:
    """Generate candidate ring seeds from harmonic FFT responses and bright islands."""
    n = raw.shape[0]
    core = det_cfg["search_size"]
    lo = (n - core) // 2
    hi = lo + core
    shape = (512, 512)

    Z = fft.rfftn(np.clip(z, -12.0, 40.0).astype(np.float32), s=shape)
    rw = np.full(power.shape[1], 2.0)
    rw[0] = rw[-1] = 1.0

    seeds: list[dict] = []
    bank = harmonic_filter_bank(round(beam, 10), tuple(det_cfg["radii"]), shape)
    for r, width, specs in bank:
        responses = []
        for H, H2 in specs:
            var = float(np.sum(H2 * power * rw[None, :]) / np.prod(shape))
            resp = fft.irfftn(Z * H, s=shape)[lo:hi, lo:hi] / math.sqrt(max(var, 1e-12))
            responses.append(resp)

        a, b, c, d, e = responses
        score = np.maximum.reduce(
            [
                a,
                (a + np.hypot(b, c)) / math.sqrt(2.0),
                (a + np.hypot(d, e)) / math.sqrt(2.0),
            ]
        )
        peaks = (score == maximum_filter(score, size=max(3, round(beam)))) & (
            score >= det_cfg["proposal_floor"]
        )
        ys, xs = np.nonzero(peaks)
        for i in np.argsort(score[ys, xs])[-16:][::-1]:
            seeds.append(
                dict(
                    x=float(xs[i] + lo),
                    y=float(ys[i] + lo),
                    r=float(r),
                    width=float(width),
                    proposal_score=float(score[ys[i], xs[i]]),
                    branch="shell_filter",
                )
            )

    max_r_px = float(det_cfg.get("max_radius_px", 34.0))
    min_r_px = min(2.5, float(min(det_cfg["radii"])))
    max_island_px = max(4000, int(math.ceil(math.pi * (max_r_px + 4.0) ** 2)))

    for smoothing in (0.0, 0.3 * beam):
        field = z if smoothing == 0 else gaussian_filter(z, smoothing)
        for threshold in (2.5, 4.0, 6.0):
            labels, _ = label(field > threshold)
            for k, slc in enumerate(find_objects(labels), 1):
                if slc is None:
                    continue
                localmask = labels[slc] == k
                ys, xs = np.nonzero(localmask)
                if len(xs) < 8 or len(xs) > max_island_px:
                    continue
                ys = ys + slc[0].start
                xs = xs + slc[1].start
                cy, cx = float(np.mean(ys)), float(np.mean(xs))
                if not (lo <= cx < hi and lo <= cy < hi):
                    continue
                r = math.sqrt(binary_fill_holes(localmask).sum() / np.pi)
                if not (min_r_px <= r <= max_r_px):
                    continue
                seeds.append(
                    dict(
                        x=cx,
                        y=cy,
                        r=r,
                        width=max(0.6, 0.18 * r),
                        proposal_score=float(
                            np.mean(field[ys, xs]) * math.sqrt(min(len(xs), 50)) / 3.0
                        ),
                        branch="intensity_island",
                    )
                )

    seeds.sort(key=lambda d: -d["proposal_score"])
    kept: list[dict] = []
    buckets: dict[tuple[int, int], list[dict]] = {}
    for s in seeds:
        key = (int((s["x"] - lo) // 16), int((s["y"] - lo) // 16))
        bucket = buckets.setdefault(key, [])
        if any(
            math.hypot(s["x"] - t["x"], s["y"] - t["y"]) < 0.6 * beam
            and abs(s["r"] - t["r"]) < max(0.45 * beam, 0.15 * min(s["r"], t["r"]))
            for t in bucket
        ):
            continue
        if len(bucket) < 3:
            bucket.append(s)

    for depth in range(3):
        layer = sorted(
            [v[depth] for v in buckets.values() if len(v) > depth],
            key=lambda s: -s["proposal_score"],
        )
        for s in layer:
            kept.append(s)
            if len(kept) >= det_cfg["max_coarse"]:
                return kept
    return kept
