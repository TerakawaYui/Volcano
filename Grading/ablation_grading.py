"""Metric-selection and ablation analysis for the standalone eCDF grading module.

Usage:
    python ablation_grading.py --catalog graded_catalog.csv \
        --human-labels human_labels.csv --out ablation/
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grade_ecdf import METRICS, compute_ecdf_scores, roc_auc  # noqa: E402


def extract_cols(rows: list[dict], spec: list[tuple[str, str, bool, bool]]) -> np.ndarray:
    cols = []
    for col, _, neg, use_log in spec:
        arr = np.array([
            float(r[col]) if r.get(col) not in (None, "") else np.nan
            for r in rows
        ], dtype=float)
        if use_log:
            arr = np.where(np.isfinite(arr), np.log10(np.maximum(1.0, arr)), np.nan)
        if neg:
            arr = -arr
        cols.append(arr)
    return np.column_stack(cols)


def eval_spec(
    catalog: list[dict],
    hum_rows: list[dict],
    y_hum: np.ndarray,
    spec: list[tuple[str, str, bool, bool]],
) -> dict[str, float]:
    X_ref = extract_cols(catalog, spec)
    X_hum = extract_cols(hum_rows, spec)
    q_h, _ = compute_ecdf_scores(X_hum, X_ref)
    q_all, _ = compute_ecdf_scores(X_ref, X_ref)
    rho, _ = spearmanr(y_hum, q_h)
    a3 = roc_auc((y_hum == 3).astype(int), q_h)
    a23 = roc_auc((y_hum >= 2).astype(int), q_h)
    pref_m = np.array([r.get("cv_status") == "preferred" for r in catalog])
    cont_m = np.array([r.get("cv_status") == "contested" for r in catalog])
    d_cv = abs(float(np.median(q_all[pref_m])) - float(np.median(q_all[cont_m]))) if (pref_m.any() and cont_m.any()) else 0.0
    return dict(rho=float(rho), auc3=float(a3), auc23=float(a23), d_cv_med=d_cv)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=pathlib.Path, required=True, help="Main pipeline result catalog CSV")
    ap.add_argument("--human-labels", type=pathlib.Path, required=True, help="Blind human ratings CSV")
    ap.add_argument("--human-features", type=pathlib.Path, default=None, help="Optional feature CSV keyed by uid")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("ablation"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.catalog.open(encoding="utf-8-sig") as f:
        catalog = list(csv.DictReader(f))

    feat_map = {}
    if args.human_features is not None and args.human_features.exists():
        with args.human_features.open(encoding="utf-8-sig") as f:
            feat_map = {r["uid"]: r for r in csv.DictReader(f)}
    mr_map = {(r.get("mosaic", ""), str(r.get("rank", ""))): r for r in catalog}

    hum_rows, y_list = [], []
    with args.human_labels.open(encoding="utf-8-sig") as f:
        for lr in csv.DictReader(f):
            hit = feat_map.get(lr.get("uid", "")) or mr_map.get((lr.get("mosaic", ""), str(lr.get("rank", ""))))
            if hit is not None:
                hum_rows.append(hit)
                y_list.append(int(lr["human_score"]))
    y_hum = np.array(y_list, dtype=int)

    base = eval_spec(catalog, hum_rows, y_hum, METRICS)
    ablation_rows = []

    def add(group: str, label: str, spec: list[tuple[str, str, bool, bool]]) -> None:
        ev = eval_spec(catalog, hum_rows, y_hum, spec)
        ablation_rows.append(dict(
            group=group,
            variant=label,
            k=len(spec),
            spearman_rho=round(ev["rho"], 4),
            delta_rho=round(ev["rho"] - base["rho"], 4),
            auc_clear=round(ev["auc3"], 4),
            delta_auc_clear=round(ev["auc3"] - base["auc3"], 4),
            auc_fairclear=round(ev["auc23"], 4),
            delta_cv_med=round(ev["d_cv_med"], 2),
        ))

    add("Full", "eCDF-6", METRICS)
    for m in METRICS:
        add("Single", f"Only {m[0]}", [m])
    for idx, m in enumerate(METRICS):
        add("LOO", f"Drop {m[0]}", [x for i, x in enumerate(METRICS) if i != idx])

    swap_post = [
        ("roughness" if c == "original_roughness" else
         "weak_arc_beams" if c == "original_weak_arc_beams" else
         "wall_fraction" if c == "original_wall_fraction" else c, l, n, lg)
        for c, l, n, lg in METRICS
    ]
    add("Design", "Post-PSF residual swap", swap_post)
    add("Design", "+ visible_fraction + arc_fraction",
        METRICS + [("original_visible_fraction", "f_cov", False, False),
                   ("original_arc_fraction", "f_arc", False, False)])
    add("Design", "+ original_contrast_sigma",
        METRICS + [("original_contrast_sigma", "f_csig", False, True)])
    add("Design", "+ precision_cv_blob_gain (orthogonality check)",
        METRICS + [("precision_cv_blob_gain", "f_cvb", False, False)])
    add("Design", "Replace full_circle_snr -> shell_snr",
        [(("shell_snr", l, n, lg) if c == "full_circle_snr" else (c, l, n, lg)) for c, l, n, lg in METRICS])

    with (args.out / "grading_ablation_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)
    print(f"Saved {len(ablation_rows)} ablation rows to {args.out / 'grading_ablation_table.csv'}")


if __name__ == "__main__":
    main()
