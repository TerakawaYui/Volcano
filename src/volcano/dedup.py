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


def deduplicate_candidates(rows: list[dict], beam: float, points: dict) -> tuple[list, dict]:
    """Only retained fits can win. No transitive matches or label-based tie breaks."""
    if not rows:
        return [], {}
    ordered = sorted(rows, key=priority)
    centers = np.array([[r["fitted_center_x"], r["fitted_center_y"]] for r in ordered])
    nearby = defaultdict(list)
    for i, j in cKDTree(centers).query_pairs(1.5 * beam):
        nearby[j].append(i)
    kept, duplicates = [], {}
    for j, row in enumerate(ordered):
        rank = row["rank"]
        for i in sorted(nearby[j]):
            other = ordered[i]
            winner = other["rank"]
            if winner in duplicates:
                continue
            small, large = sorted((row["r"], other["r"]))
            distance = float(np.linalg.norm(centers[j] - centers[i]))
            if distance > small or small < .70 * large:
                continue
            geometry = distance <= .45 * small
            if not geometry and large - small > .5 * beam:
                continue
            score = overlap(points[rank], points[winner], beam)
            if geometry or score >= .70:
                duplicates[rank] = dict(duplicate_of_rank=winner,
                                        match="center" if geometry else "rim",
                                        rim_overlap=score, separation_beams=distance / beam)
                break
        else:
            kept.append(row)
    return kept, duplicates

