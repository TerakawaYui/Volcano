"""Standalone, decoupled eCDF percentile-rank visual clarity grading for Volcano.

Runs purely from the main pipeline's exported catalog CSV—zero dependency on
``src/volcano``, FITS files, or SQLite checkpoints.

Computes the parameter-free 6-metric empirical CDF mean Q_pct in [0, 100] and
assigns equal-count tertiles (P33.3 / P66.7): clear / fair / tentative.

Usage:
    python grade_ecdf.py --input result_catalog.csv --out graded_outputs/
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

METRICS: list[tuple[str, str, bool, bool]] = [
    # (catalog_column, component_label, negate_lower_is_better, log10_transform)
    ("original_roughness",      "f_smooth", True,  False),
    ("original_weak_arc_beams", "f_cont",   False, False),
    ("original_wall_fraction",  "f_wall",   False, False),
    ("q",                       "f_round",  False, False),
    ("full_circle_snr",         "f_snr",    False, True),
    ("relative_depth",          "f_cavity", False, False),
]


def extract_matrix(rows: list[dict]) -> np.ndarray:
    cols = []
    for col, _, negate, use_log in METRICS:
        vals = []
        for r in rows:
            raw = r.get(col, "")
            if raw is None or raw == "":
                vals.append(np.nan)
            else:
                try:
                    v = float(raw)
                    vals.append(v if np.isfinite(v) else np.nan)
                except (ValueError, TypeError):
                    vals.append(np.nan)
        arr = np.array(vals, dtype=float)
        if use_log:
            arr = np.where(np.isfinite(arr), np.log10(np.maximum(1.0, arr)), np.nan)
        if negate:
            arr = -arr
        cols.append(arr)
    return np.column_stack(cols)


def compute_ecdf_scores(X_target: np.ndarray, X_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mid-rank empirical CDF percentile ranks averaged equally across the 6 metrics."""
    comp = np.zeros_like(X_target, dtype=float)
    for j in range(X_ref.shape[1]):
        ref = np.sort(X_ref[np.isfinite(X_ref[:, j]), j])
        v = X_target[:, j]
        left = np.searchsorted(ref, v, side="left")
        right = np.searchsorted(ref, v, side="right")
        cdf = 0.5 * (left + right) / max(1, len(ref))
        cdf[~np.isfinite(v)] = 0.0
        comp[:, j] = cdf
    return 100.0 * comp.mean(axis=1), comp


def roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = y_bin == 1, y_bin == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, cnts = np.unique(scores, return_inverse=True, return_counts=True)
    avg = (np.bincount(inv, weights=ranks) / cnts)[inv]
    return float((avg[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def plot_validation(
    rows: list[dict],
    q_pct: np.ndarray,
    grades: np.ndarray,
    t_lo: float,
    t_hi: float,
    hum_y: np.ndarray | None,
    hum_q: np.ndarray | None,
    out_base: pathlib.Path,
) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#475569",
    })
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    c_clear, c_fair, c_tent, c_navy = "#1D7A5F", "#D98A2B", "#B84A4A", "#1F2A44"

    ax = axs[0, 0]
    if hum_y is not None and hum_q is not None:
        rho, _ = spearmanr(hum_y, hum_q)
        rng = np.random.default_rng(7)
        for sc, col in ((1, c_tent), (2, c_fair), (3, c_clear)):
            vals = hum_q[hum_y == sc]
            ax.scatter(
                np.full_like(vals, sc) + rng.uniform(-0.18, 0.18, len(vals)),
                vals, s=11, alpha=0.55, color=col, edgecolors="none",
            )
            p25, med, p75 = np.percentile(vals, [25, 50, 75])
            ax.plot([sc - 0.25, sc + 0.25], [med, med], color=c_navy, lw=1.6)
            ax.plot([sc, sc], [p25, p75], color=c_navy, lw=1.2)
        ax.axhline(t_hi, color=c_clear, ls="--", lw=0.9, label=rf"$P_{{66.7}}={t_hi:.1f}$")
        ax.axhline(t_lo, color=c_tent, ls=":", lw=0.9, label=rf"$P_{{33.3}}={t_lo:.1f}$")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([
            f"1: Unclear\n(n={int((hum_y == 1).sum())})",
            f"2: Fair\n(n={int((hum_y == 2).sum())})",
            f"3: Clear\n(n={int((hum_y == 3).sum())})",
        ])
        ax.set_ylabel(r"eCDF Clarity Score $Q_{\rm pct}$")
        ax.set_ylim(5, 100)
        ax.set_title(rf"(a) Blind Check ($n={len(hum_y)},\ \rho={rho:+.3f}$)", fontsize=8.6, fontweight="bold", loc="left")
        ax.legend(fontsize=6.8, frameon=False, loc="upper left")
        ax.grid(axis="y", color="#E2E8F0", lw=0.5)
    else:
        ax.hist(q_pct, bins=25, color=c_navy, alpha=0.75)
        ax.axvline(t_hi, color=c_clear, ls="--", lw=1.0)
        ax.axvline(t_lo, color=c_tent, ls=":", lw=1.0)
        ax.set_xlabel(r"eCDF Clarity Score $Q_{\rm pct}$")
        ax.set_ylabel("Count")
        ax.set_title(r"(a) $Q_{\rm pct}$ Distribution", fontsize=8.6, fontweight="bold", loc="left")

    ax = axs[0, 1]
    order = sorted(
        set(r.get("survey_group", "all") for r in rows),
        key=lambda g: -np.median(q_pct[[r.get("survey_group", "all") == g for r in rows]]),
    )
    y_pos = np.arange(len(order))
    p_c = np.array([100 * np.sum(grades[[r.get("survey_group", "all") == g for r in rows]] == "clear") / max(1, sum(r.get("survey_group", "all") == g for r in rows)) for g in order])
    p_f = np.array([100 * np.sum(grades[[r.get("survey_group", "all") == g for r in rows]] == "fair") / max(1, sum(r.get("survey_group", "all") == g for r in rows)) for g in order])
    p_t = np.array([100 * np.sum(grades[[r.get("survey_group", "all") == g for r in rows]] == "tentative") / max(1, sum(r.get("survey_group", "all") == g for r in rows)) for g in order])
    ax.barh(y_pos, p_c, color=c_clear, height=0.68, label="clear")
    ax.barh(y_pos, p_f, left=p_c, color=c_fair, height=0.68, label="fair")
    ax.barh(y_pos, p_t, left=p_c + p_f, color=c_tent, height=0.68, label="tentative")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{g} ({sum(r.get('survey_group', 'all') == g for r in rows)})" for g in order], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Fraction of detections (%)")
    ax.set_title(f"(b) Tertiles by Survey (N={len(rows):,})", fontsize=8.6, fontweight="bold", loc="left")
    ax.legend(fontsize=6.8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34))

    ax = axs[1, 0]
    bins = np.linspace(5, 98, 23)
    for cs, fill in (("preferred", True), ("contested", False)):
        m = np.array([r.get("cv_status", "") == cs for r in rows])
        if not m.any():
            continue
        lbl = f"{cs} (n={m.sum()}, med={np.median(q_pct[m]):.1f})"
        if fill:
            ax.hist(q_pct[m], bins=bins, density=True, alpha=0.55, color=c_navy, label=lbl)
        else:
            ax.hist(q_pct[m], bins=bins, density=True, histtype="step", lw=1.6, color="#D95F02", label=lbl)
    ax.axvline(t_hi, color=c_clear, ls="--", lw=0.9)
    ax.axvline(t_lo, color=c_tent, ls=":", lw=0.9)
    ax.set_xlabel(r"eCDF Clarity Score $Q_{\rm pct}$")
    ax.set_ylabel("Probability density")
    ax.set_title("(c) Decoupling from CV Status", fontsize=8.6, fontweight="bold", loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax.grid(axis="y", color="#E2E8F0", lw=0.5)

    ax = axs[1, 1]
    for mode, col in (("full", c_clear), ("arc", c_fair)):
        m = np.array([r.get("support_mode", "") == mode for r in rows])
        if m.any():
            ax.hist(
                q_pct[m], bins=bins, density=True, alpha=0.45, color=col,
                label=f"{mode} (n={m.sum()}, med={np.median(q_pct[m]):.1f})",
            )
    ax.axvline(t_hi, color=c_clear, ls="--", lw=0.9)
    ax.axvline(t_lo, color=c_tent, ls=":", lw=0.9)
    ax.set_xlabel(r"eCDF Clarity Score $Q_{\rm pct}$")
    ax.set_ylabel("Probability density")
    ax.set_ylim(0, 0.042)
    ax.set_title("(d) Closed Rings vs. Partial Arcs", fontsize=8.6, fontweight="bold", loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E2E8F0", lw=0.5)

    fig.tight_layout(h_pad=2.1, w_pad=1.8, rect=(0.0, 0.0, 0.985, 1.0))
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"), dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=pathlib.Path, required=True, help="Main pipeline result catalog CSV")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory")
    ap.add_argument("--reference", type=pathlib.Path, default=None, help="Optional reference CSV for eCDF")
    ap.add_argument("--human-labels", type=pathlib.Path, default=None, help="Optional blind labels CSV for validation")
    ap.add_argument("--human-features", type=pathlib.Path, default=None, help="Optional feature CSV keyed by uid")
    ap.add_argument("--no-plot", action="store_true", help="Skip validation figure generation")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty catalog: {args.input}")

    ref_rows = rows
    if args.reference is not None:
        with args.reference.open(encoding="utf-8-sig") as f:
            ref_rows = list(csv.DictReader(f))

    X_tgt = extract_matrix(rows)
    X_ref = extract_matrix(ref_rows)
    q_pct, comp = compute_ecdf_scores(X_tgt, X_ref)
    q_ref = q_pct if args.reference is None else compute_ecdf_scores(X_ref, X_ref)[0]
    t_lo, t_hi = [float(v) for v in np.percentile(q_ref, [33.333333, 66.666667])]
    grades = np.where(q_pct >= t_hi, "clear", np.where(q_pct >= t_lo, "fair", "tentative"))
    grade_int = np.where(q_pct >= t_hi, 2, np.where(q_pct >= t_lo, 1, 0))

    hum_y = hum_q = None
    val_summary: dict = {}
    if args.human_labels is not None and args.human_labels.exists():
        feat_map = {}
        if args.human_features is not None and args.human_features.exists():
            with args.human_features.open(encoding="utf-8-sig") as f:
                feat_map = {r["uid"]: r for r in csv.DictReader(f)}
        mr_map = {(r.get("mosaic", ""), str(r.get("rank", ""))): r for r in rows}
        h_rows, h_scores = [], []
        with args.human_labels.open(encoding="utf-8-sig") as f:
            for lr in csv.DictReader(f):
                hit = feat_map.get(lr.get("uid", "")) or mr_map.get((lr.get("mosaic", ""), str(lr.get("rank", ""))))
                if hit is not None:
                    h_rows.append(hit)
                    h_scores.append(int(lr["human_score"]))
        if h_rows:
            hum_y = np.array(h_scores, dtype=int)
            hum_q, _ = compute_ecdf_scores(extract_matrix(h_rows), X_ref)
            hum_g = np.where(hum_q >= t_hi, "clear", np.where(hum_q >= t_lo, "fair", "tentative"))
            rho, _ = spearmanr(hum_y, hum_q)
            val_summary = {
                "n_human": len(hum_y),
                "spearman_rho": round(float(rho), 4),
                "auc_clear_3_vs_12": round(roc_auc((hum_y == 3).astype(int), hum_q), 4),
                "auc_fairclear_23_vs_1": round(roc_auc((hum_y >= 2).astype(int), hum_q), 4),
                "tier_human_means": {
                    g: round(float(np.mean(hum_y[hum_g == g])), 3)
                    for g in ("clear", "fair", "tentative") if np.any(hum_g == g)
                },
            }

    graded_rows = []
    for i, r in enumerate(rows):
        out = dict(r)
        out["Q_pct"] = f"{q_pct[i]:.2f}"
        out["grade_ecdf"] = str(grades[i])
        out["grade_ecdf_score"] = int(grade_int[i])
        for j, (_, label, _, _) in enumerate(METRICS):
            out[label] = f"{comp[i, j]:.4f}"
        graded_rows.append(out)

    with (args.out / "graded_catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(graded_rows[0].keys()))
        w.writeheader()
        w.writerows(graded_rows)

    prod_rows = []
    for grp in sorted(set(r.get("survey_group", "all") for r in graded_rows)):
        sub = [r for r in graded_rows if r.get("survey_group", "all") == grp]
        qv = [float(r["Q_pct"]) for r in sub]
        cnt = Counter(r["grade_ecdf"] for r in sub)
        prod_rows.append(dict(
            survey_group=grp,
            N=len(sub),
            clear=cnt["clear"],
            fair=cnt["fair"],
            tentative=cnt["tentative"],
            Q_pct_med=round(float(np.median(qv)), 1),
            preferred=sum(r.get("cv_status") == "preferred" for r in sub),
            contested=sum(r.get("cv_status") == "contested" for r in sub),
        ))
    with (args.out / "grading_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prod_rows[0].keys()))
        w.writeheader()
        w.writerows(prod_rows)

    meta = {
        "method": "ecdf_tertile",
        "n_catalog": len(rows),
        "n_reference": len(ref_rows),
        "metrics": [{"column": c, "label": l, "negated": n, "log10": lg} for c, l, n, lg in METRICS],
        "tertile_cutoffs": {"P33.3": round(t_lo, 4), "P66.7": round(t_hi, 4)},
        "tier_counts": dict(Counter(grades.tolist())),
        "validation_against_human": val_summary,
    }
    (args.out / "grading_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not args.no_plot:
        plot_validation(rows, q_pct, grades, t_lo, t_hi, hum_y, hum_q, args.out / "grading_ecdf_validation")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
