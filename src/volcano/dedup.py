"""Deduplicate across overlapping windows using geometry and supported rim samples."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from volcano.scoring import priority


def support_points(row: dict, fit: dict) -> np.ndarray:
    angles = np.asarray(fit["_wall_angles"])[np.asarray(fit["_wall_good"], dtype=bool)]
    radius = fit["r"] / np.sqrt(
        1 + fit["e1"] * np.cos(2 * angles) + fit["e2"] * np.sin(2 * angles)
    )
    return np.column_stack((row["fitted_center_x"] + radius * np.cos(angles),
                            row["fitted_center_y"] + radius * np.sin(angles)))


def overlap(a: np.ndarray, b: np.ndarray, beam: float) -> float:
    """Harmonic mean of the fractions matching within half a beam, both ways."""
    if not len(a) or not len(b):
        return 0.
    distances = np.linalg.norm(a[:, None] - b, axis=2)
    u, v = (np.mean(distances.min(axis=i) <= .5 * beam) for i in (0, 1))
    return float(2 * u * v / (u + v)) if u + v else 0.


def convolved_template_cosine(
    r1_arcsec: float,
    e1_1: float,
    e2_1: float,
    w1_arcsec: float,
    r2_arcsec: float,
    e1_2: float,
    e2_2: float,
    w2_arcsec: float,
    dx_arcsec: float,
    dy_arcsec: float,
    beam_arcsec: float,
) -> float:
    """Cosine similarity (NCC) between two beam-convolved elliptical ring templates.

    Used in single-FITS deduplication (conv_cos >= 0.45) to catch shifted-center
    and arc-vs-ring duplicate fits missed by strict center-radius gates.
    """
    sig1 = float(np.hypot(beam_arcsec / 2.35482, max(0.0, w1_arcsec) * 0.5))
    sig2 = float(np.hypot(beam_arcsec / 2.35482, max(0.0, w2_arcsec) * 0.5))
    sig_pair = max(sig1, sig2, 0.12 * min(r1_arcsec, r2_arcsec), 0.5)
    x_min = min(-r1_arcsec, dx_arcsec - r2_arcsec) - 3.0 * sig_pair
    x_max = max(r1_arcsec, dx_arcsec + r2_arcsec) + 3.0 * sig_pair
    y_min = min(-r1_arcsec, dy_arcsec - r2_arcsec) - 3.0 * sig_pair
    y_max = max(r1_arcsec, dy_arcsec + r2_arcsec) + 3.0 * sig_pair
    nx = int(min(96, max(40, np.ceil((x_max - x_min) / (sig_pair / 2.5)))))
    ny = int(min(96, max(40, np.ceil((y_max - y_min) / (sig_pair / 2.5)))))
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    def _ring(cx: float, cy: float, r_as: float, e1: float, e2: float, sig: float) -> np.ndarray:
        dx = xx - cx
        dy = yy - cy
        rho = np.sqrt(np.maximum(0.0, (1.0 + e1) * dx * dx + (1.0 - e1) * dy * dy + 2.0 * e2 * dx * dy))
        return np.exp(-0.5 * ((rho - r_as) / sig) ** 2)

    t1 = _ring(0.0, 0.0, r1_arcsec, e1_1, e2_1, sig1)
    t2 = _ring(dx_arcsec, dy_arcsec, r2_arcsec, e1_2, e2_2, sig2)
    denom = float(np.sqrt(np.sum(t1 * t1)) * np.sqrt(np.sum(t2 * t2)))
    return float(np.sum(t1 * t2) / max(1e-12, denom))


def deduplicate_candidates(
    rows: list[dict],
    beam: float,
    points: dict,
    dedup_cfg: dict | None = None,
) -> tuple[list, dict]:
    """Deduplicate within a single FITS image. No transitive matches or label-only overrides.

    Combines the original center/rim overlap test with a similar-scale beam-convolved
    elliptical-ring cosine similarity test (r_ratio >= 0.70 and conv_cos >= 0.45) to catch
    shifted-center and arc-vs-ring duplicate fits inside the same mosaic.
    Cross-FITS deduplication during master-catalog assembly is a separate downstream step.
    """
    if not rows:
        return [], {}
    dcfg = dedup_cfg or {}
    min_r_ratio = float(dcfg.get("min_radius_ratio", 0.70))
    min_conv_cos = float(dcfg.get("min_conv_cos", 0.45))
    max_sep_beams = float(dcfg.get("max_center_sep_beams", 3.0))
    max_sep_rsum = float(dcfg.get("max_center_sep_rsum_factor", 1.5))

    ordered = sorted(rows, key=priority)
    centers = np.array([[r["fitted_center_x"], r["fitted_center_y"]] for r in ordered])
    radii = np.array([float(r["r"]) for r in ordered])
    search_cap = max(
        1.5 * beam,
        max_sep_beams * beam,
        max_sep_rsum * 2.0 * float(radii.max()),
    )
    nearby = defaultdict(list)
    for i, j in cKDTree(centers).query_pairs(search_cap):
        nearby[j].append(i)

    kept, duplicates = [], {}
    for j, row in enumerate(ordered):
        rank = row["rank"]
        for i in sorted(nearby[j]):
            other = ordered[i]
            winner = other["rank"]
            if winner in duplicates:
                continue
            small, large = sorted((float(row["r"]), float(other["r"])))
            if small < min_r_ratio * large:
                continue
            distance = float(np.linalg.norm(centers[j] - centers[i]))
            if distance > max(max_sep_beams * beam, max_sep_rsum * (small + large)):
                continue

            # Original tight geometry / rim match (within 1.5 beams)
            geometry = distance <= small and distance <= 0.45 * small
            score = 0.0
            if distance <= min(small, 1.5 * beam) and (geometry or large - small <= 0.5 * beam):
                score = overlap(points[rank], points[winner], beam)
                if geometry or score >= 0.70:
                    duplicates[rank] = dict(
                        duplicate_of_rank=winner,
                        match="center" if geometry else "rim",
                        rim_overlap=score,
                        conv_cos=None,
                        separation_beams=distance / beam,
                    )
                    break

            # Beam-convolved elliptical ring overlap (pixel units, survey-independent)
            if min_conv_cos <= 1.0:
                dx = float(centers[i, 0] - centers[j, 0])
                dy = float(centers[i, 1] - centers[j, 1])
                cos_sim = convolved_template_cosine(
                    float(row["r"]),
                    float(row.get("e1", 0.0)),
                    float(row.get("e2", 0.0)),
                    float(row.get("width", 1.0)),
                    float(other["r"]),
                    float(other.get("e1", 0.0)),
                    float(other.get("e2", 0.0)),
                    float(other.get("width", 1.0)),
                    dx,
                    dy,
                    beam,
                )
                if cos_sim >= min_conv_cos:
                    duplicates[rank] = dict(
                        duplicate_of_rank=winner,
                        match="conv_template",
                        rim_overlap=score,
                        conv_cos=cos_sim,
                        separation_beams=distance / beam,
                    )
                    break
        else:
            kept.append(row)
    return kept, duplicates

