"""Single-window detection orchestrator connecting Stages 1 -> 2 -> 3 -> Scoring.

Reading ``detect_window`` top to bottom gives the exact linear execution flow
described in Paper Section 2.2 without circular imports or hidden side effects.
"""

from __future__ import annotations

import math
import time

import numpy as np

from volcano.background import estimate_background, estimate_noise_psd
from volcano.config import load_config
from volcano.modeling import LocalFit, fit_modulated_ring, fit_ring_modes
from volcano.scoring import check_cv_prerequisites, evaluate_baseline_gate, grade_candidate
from volcano.seeding import EnvelopeIndex, propose_seeds
from volcano.validation import compare_nonring_cv, measure_original_wall, measure_wall


def _select_coarse_seeds(
    raw: np.ndarray,
    smap: np.ndarray,
    emission: np.ndarray,
    proposals: list[dict],
    beam: float,
    power: np.ndarray,
    det_cfg: dict,
) -> list[dict]:
    """Screen matched-filter seeds via quick full-ring evaluation and diversify spatially."""
    coarse = []
    for seed in proposals:
        local = LocalFit(raw, smap, emission, seed, beam, power, det_cfg)
        best = None
        factors = (1.0, 0.72) if seed["branch"] == "intensity_island" else (1.0,)
        for factor in factors:
            p = [
                seed["x"],
                seed["y"],
                max(2.4, seed["r"] * factor),
                0.0,
                0.0,
                max(0.5, seed["width"] * factor),
            ]
            fit = local.evaluate(p)
            summary = local.summarize_fit(p, fit, ("full", 0.0, 0.0))
            if (
                summary
                and summary["effective_arc_beams"] >= 1.8
                and (best is None or summary["shell_snr"] > best[0])
            ):
                best = (summary["shell_snr"], seed | dict(r=p[2], width=p[-1]))
        if best:
            coarse.append(best)

    coarse.sort(key=lambda item: -item[0])
    buckets: dict[tuple[int, int], list[tuple[float, dict]]] = {}
    for snr, seed in coarse:
        key = (int(seed["x"] // 16), int(seed["y"] // 16))
        buckets.setdefault(key, []).append((snr, seed))

    diversified = []
    for depth in range(3):
        diversified.extend(
            sorted(
                [v[depth] for v in buckets.values() if len(v) > depth],
                key=lambda item: -item[0],
            )
        )

    selected: list[dict] = []
    for _, seed in diversified:
        if any(
            math.hypot(seed["x"] - t["x"], seed["y"] - t["y"]) < 0.9 * beam
            and abs(seed["r"] - t["r"]) < max(0.7 * beam, 0.2 * seed["r"])
            for t in selected
        ):
            continue
        selected.append(seed)
        if len(selected) >= det_cfg["max_refine"]:
            break
    return selected


def _assess_and_grade(
    raw: np.ndarray, row: dict, beam: float, cfg: dict
) -> dict:
    """Run 4-fold spatial-block CV if baseline gates pass, then grade."""
    for key in list(row):
        if key.startswith("precision_cv_") or key in (
            "precision_fold_losses",
            "precision_best_nonring_blob",
        ):
            row.pop(key)

    row.update(
        precision_checked=True,
        precision_version="center_safe_nonring_v1",
        beam_fwhm_px=float(beam),
        radius_beams=float(row["r"] / beam),
    )

    base = evaluate_baseline_gate(row, cfg)
    if base["tier"] == "result" and not check_cv_prerequisites(row, cfg):
        try:
            row.update(compare_nonring_cv(raw, row, beam, cfg["detection"]))
        except Exception as error:
            row["precision_control_error"] = repr(error)
    else:
        row["precision_control_error"] = "not_attempted_common_evidence_gate"

    row.update(grade_candidate(row, cfg))
    return row


def _select_best_model(
    raw: np.ndarray,
    smap: np.ndarray,
    emission: np.ndarray,
    best: dict,
    beam: float,
    power: np.ndarray,
    cfg: dict,
    envelopes: EnvelopeIndex | None,
    origin: tuple[int, int],
    allow_modulated: bool,
) -> tuple[dict, bool]:
    """Compare best arc/ring, closed ring, and optional m = 1 modulated ring."""
    full = best.pop("_full_fit", None)
    choices = [best]
    attempted = False

    for row in choices + ([full] if full is not None else []):
        row.update(measure_original_wall(raw, row, beam))

    if full is not None:
        full["envelope_supported"] = bool(
            envelopes is not None
            and envelopes.matches(
                full["x"] + origin[0], full["y"] + origin[1], full["r"], beam
            )
        )
        full.update(measure_wall(raw, full, beam))
        choices.append(full)

    mod_cfg = cfg["modulated_ring"]
    reference = full if full is not None else best
    if (
        allow_modulated
        and reference["envelope_supported"]
        and reference["shell_snr"] >= cfg["scoring"]["high_snr"]
        and reference["original_wall_fraction"] >= mod_cfg["min_original_fraction"]
        and reference["original_wall_inner_drop"] >= cfg["wall"]["weak"]["inner_drop"]
        and reference["original_wall_outer_drop"] >= cfg["wall"]["weak"]["outer_drop"]
        and reference["original_cavity_depth"] >= mod_cfg["min_original_cavity"]
    ):
        attempted = True
        extra = fit_modulated_ring(
            raw,
            smap,
            emission,
            best["_seed"],
            beam,
            power,
            cfg["detection"],
            mod_cfg,
            reference["_parameters"],
        )
        if extra is not None:
            extra["envelope_supported"] = bool(
                envelopes is not None
                and envelopes.matches(
                    extra["x"] + origin[0], extra["y"] + origin[1], extra["r"], beam
                )
            )
            extra.update(measure_wall(raw, extra, beam))
            extra.update(measure_original_wall(raw, extra, beam))
            if (
                extra["original_wall_fraction"] >= mod_cfg["min_original_fraction"]
                and extra["original_cavity_depth"] >= mod_cfg["min_original_cavity"]
            ):
                choices.append(extra)

    for row in choices:
        if (
            row["original_wall_fraction"] < mod_cfg["min_original_weak_fraction"]
            or row["original_wall_inner_drop"] < 0.25
        ):
            row["original_wall_veto"] = True

    for row in choices:
        _assess_and_grade(raw, row, beam, cfg)

    level = {"excluded": 0, "unconfirmed_result": 1, "result": 2}

    def model_rank(row: dict):
        tier = (
            "excluded"
            if row.get("original_wall_veto", False)
            else grade_candidate(row, cfg)["tier"]
        )
        return (
            level[tier],
            row.get("model_family") == "modulated_full_ring",
            row["shell_snr"],
        )

    chosen = max(choices, key=model_rank)
    chosen["alternative_model_summary"] = [
        dict(
            family=r.get("model_family", r["support_mode"]),
            tier=(
                "excluded"
                if r.get("original_wall_veto", False)
                else grade_candidate(r, cfg)["tier"]
            ),
            snr=r["shell_snr"],
        )
        for r in choices
    ]
    return chosen, attempted


def deduplicate_local_fits(fitted: list[dict], beam: float) -> list[dict]:
    """Suppress overlapping fits within a search window, keeping higher-grade rings."""
    levels = {"result": 0, "unconfirmed_result": 1, "excluded": 2}

    def priority(row: dict):
        gains = [row.get("precision_cv_disk_gain"), row.get("precision_cv_blob_gain")]
        margin = min(
            (
                float(v)
                if isinstance(v, (int, float, np.integer, np.floating))
                and np.isfinite(v)
                else -1e30
            )
            for v in gains
        )
        return levels.get(row.get("tier"), 2), -margin, -row["shell_snr"]

    kept: list[dict] = []
    for row in sorted(fitted, key=priority):
        if any(
            math.hypot(row["x"] - t["x"], row["y"] - t["y"]) < 0.6 * beam
            and abs(row["r"] - t["r"]) < max(0.5 * beam, 0.18 * row["r"])
            for t in kept
        ):
            continue
        kept.append(row)
    return kept


def detect_window(
    raw: np.ndarray,
    beam: float,
    cfg: dict | None = None,
    envelopes: EnvelopeIndex | None = None,
    origin: tuple[int, int] = (0, 0),
) -> dict:
    """Run Stages 1–3 and quality grading on a single context window."""
    if cfg is None:
        cfg = load_config()
    det_cfg = cfg["detection"]

    start = time.time()
    _, smap, z, emission, good = estimate_background(raw, beam, mesh=det_cfg["mesh"])
    if good.sum() < 80:
        return dict(
            candidates=[],
            proposals=[],
            proposal_n=0,
            refined_n=0,
            status="insufficient_background",
            elapsed_seconds=time.time() - start,
        )

    # Stage 1: Empirical PSD + harmonic matched-filter seeding
    power = estimate_noise_psd(z, good, beam)
    proposals = propose_seeds(raw, z, beam, power, det_cfg)
    if envelopes is not None:
        proposals = [
            p
            for p in proposals
            if envelopes.matches(
                p["x"] + origin[0],
                p["y"] + origin[1],
                p["r"],
                beam,
                eta=0.70,
                low=0.30,
                high=2.0,
            )
        ]

    selected = _select_coarse_seeds(raw, smap, emission, proposals, beam, power, det_cfg)

    # Stage 2: Joint pixel-level forward modeling + transverse wall profiling
    fitted = []
    for seed in selected:
        result = fit_ring_modes(raw, smap, emission, seed, beam, power, det_cfg)
        if result is not None:
            result["envelope_supported"] = bool(
                envelopes is not None
                and envelopes.matches(
                    result["x"] + origin[0], result["y"] + origin[1], result["r"], beam
                )
            )
            result.update(measure_wall(raw, result, beam))
            fitted.append(result)

    # Stage 3 & Scoring: Unsubtracted wall veto, modulated ring check, 4-fold CV & grading
    fitted.sort(key=lambda p: -p["shell_snr"])
    budget = cfg["modulated_ring"]["max_per_window"]
    updated = []
    for row in fitted:
        chosen, attempted = _select_best_model(
            raw, smap, emission, row, beam, power, cfg, envelopes, origin, budget > 0
        )
        budget -= int(attempted)
        updated.append(chosen)

    kept = deduplicate_local_fits(updated, beam)
    return dict(
        candidates=kept,
        proposals=proposals,
        proposal_n=len(proposals),
        refined_n=len(updated),
        source_mask_fraction=float(emission.mean()),
        background_valid_fraction=float(good.mean()),
        elapsed_seconds=time.time() - start,
    )
