"""Pipeline configuration loading, survey scale resolution, and schema checks."""

import copy
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def merge(base, override):
    """Recursively update `base` with keys validated against the default schema."""
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a mapping")
            merge(base[key], value)
        else:
            base[key] = value


def is_meerkat_product(metadata):
    """Identify Galactic Plane MeerKAT mosaics (`|b| <= 10 deg`) for 1-arcmin alignment."""
    if not isinstance(metadata, dict):
        return False

    tel = str(metadata.get("telescop", "")).lower()
    ins = str(metadata.get("instrume", "")).lower()
    obj = str(metadata.get("object", "")).lower()
    src_path = Path(str(metadata.get("source_fits", "")))
    src = src_path.name.lower()
    parts = {p.lower() for p in src_path.parts}

    is_mk = "meerkat" in tel or "meerkat" in ins or "meerkat" in src
    if not is_mk:
        px = metadata.get("pixel_scale_arcsec")
        bm = metadata.get("beam_arcsec")
        if bm is None and px and metadata.get("beam_fwhm_px"):
            bm = float(px) * float(metadata["beam_fwhm_px"])
        is_mk = (
            not tel
            and isinstance(px, (int, float))
            and isinstance(bm, (int, float))
            and 0.8 <= float(px) <= 2.0
            and 3.5 <= float(bm) <= 10.5
        )
    if not is_mk:
        return False

    # Magellanic Cloud mosaics (LMC/SMC) scale freely with beam width rather than
    # imposing the Galactic Plane 1-arcmin catalogue comparison cutoff.
    if obj.startswith(("lmc", "smc")) or "lmc" in parts or "smc" in parts:
        return False
    gal_b = metadata.get("center_gal_lat_deg")
    if isinstance(gal_b, (int, float)) and math.isfinite(gal_b) and abs(float(gal_b)) > 10.0:
        return False

    return True


def build_geometric_radii(r_min, r_max, base_radii):
    """Generate a log-spaced matched-filter radius grid preserving baseline cadence."""
    r_min = float(r_min)
    r_max = float(r_max)
    if r_max <= r_min * 1.05:
        return [round(r_min, 3)]

    base = sorted(float(r) for r in base_radii)
    base_step = (
        (base[-1] / base[0]) ** (1.0 / max(1, len(base) - 1))
        if len(base) >= 2 and base[0] > 0
        else 1.18
    )
    n_steps = max(4, int(round(math.log(r_max / r_min) / math.log(base_step))) + 1)
    grid = np.geomspace(r_min, r_max, n_steps)
    return [round(float(v), 3) for v in grid]


def target_seed_max_px(joint_cfg, metadata, max_radius_arcsec=None):
    """Determine the maximum matched-filter seed radius in pixels for a FITS product."""
    fft_cap = float(joint_cfg.get("fft_max_radius_px", 60.0))
    headroom = float(joint_cfg.get("fit_headroom_factor", 1.06))
    safe_seed_cap = fft_cap / max(headroom, 1.0)

    px_arcsec = float(metadata["pixel_scale_arcsec"])
    beam_px = float(metadata["beam_fwhm_px"])
    ref_beam = float(joint_cfg.get("reference_beam_px", 3.6363583471151304))
    base_max = float(max(joint_cfg["radii"]))
    ratio = beam_px / ref_beam if joint_cfg.get("scale_with_beam", True) else 1.0

    if max_radius_arcsec is not None:
        seed_max = float(max_radius_arcsec) / px_arcsec
        mode = "explicit_arcsec"
    elif is_meerkat_product(metadata) and joint_cfg.get("meerkat_max_radius_arcsec"):
        seed_max = float(joint_cfg["meerkat_max_radius_arcsec"]) / px_arcsec
        mode = "meerkat_catalog_arcsec"
    else:
        seed_max = base_max * ratio
        mode = "beam_scaled"

    return min(seed_max, safe_seed_cap), mode


def resolved_joint(joint_cfg, wall_cfg=None, metadata=None, max_radius_arcsec=None):
    """Resolve pixel-space matched-filter radii and fitting bounds for a FITS image."""
    cfg = copy.deepcopy(joint_cfg)
    if wall_cfg is not None:
        cfg["wall"] = copy.deepcopy(wall_cfg)
    if not isinstance(metadata, dict) or "beam_fwhm_px" not in metadata:
        return cfg

    beam_px = float(metadata["beam_fwhm_px"])
    ref_beam = float(cfg.get("reference_beam_px", 3.6363583471151304))
    ratio = beam_px / ref_beam if cfg.get("scale_with_beam", True) else 1.0

    base_min = float(min(cfg["radii"]))
    r_min = max(2.4, base_min * ratio)
    r_seed_max, scale_mode = target_seed_max_px(cfg, metadata, max_radius_arcsec)
    r_seed_max = max(r_seed_max, r_min * 1.15)

    fft_cap = float(cfg.get("fft_max_radius_px", 60.0))
    headroom = float(cfg.get("fit_headroom_factor", 1.06))
    cfg["radii"] = build_geometric_radii(r_min, r_seed_max, joint_cfg["radii"])
    cfg["max_radius_px"] = round(min(fft_cap, r_seed_max * headroom), 4)
    cfg["scale_mode"] = scale_mode
    return cfg


def load_config(path=None):
    """Load default pipeline parameters, apply optional overrides, and validate bounds."""
    cfg = json.loads((ROOT / "settings/defaults.json").read_text(encoding="utf-8"))
    if path:
        merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))

    joint = cfg["joint"]
    proposals = cfg["proposals"]
    angular = joint["full_ring"]

    if (
        type(angular["max_per_window"]) is not int
        or not 1 <= angular["max_per_window"] <= joint["max_refine"]
    ):
        raise ValueError("Invalid angular refinement budget")

    for key in (
        "min_original_fraction",
        "min_original_weak_fraction",
        "min_cv_disk_gain",
    ):
        if not isinstance(angular[key], (int, float)) or not 0 <= angular[key] <= 1:
            raise ValueError(f"Invalid angular fraction or gain: {key}")

    if (
        not math.isfinite(angular["min_original_cavity"])
        or angular["min_original_cavity"] < 0
    ):
        raise ValueError("Invalid original cavity threshold")

    for key in (
        "context_size",
        "search_size",
        "stride",
        "mesh",
        "max_coarse",
        "max_refine",
        "geometry_nfev",
        "arc_nfev",
    ):
        if (
            not isinstance(joint[key], int)
            or isinstance(joint[key], bool)
            or joint[key] < 1
        ):
            raise ValueError(f"joint.{key} must be a positive integer")

    if not joint["search_size"] <= joint["context_size"] <= 512:
        raise ValueError("search_size and context_size must fit the 512x512 FFT grid")
    if (joint["context_size"] - joint["search_size"]) % 2 or joint["stride"] > joint[
        "search_size"
    ]:
        raise ValueError("Symmetric context halo and covering stride are required")

    fft_cap = float(joint.get("fft_max_radius_px", 60.0))
    halo = (joint["context_size"] - joint["search_size"]) // 2
    if not (10.0 <= fft_cap <= 64.0 and math.ceil(1.8 * fft_cap) <= halo):
        raise ValueError("fft_max_radius_px exceeds the non-wrapping context halo")

    if joint["max_refine"] > joint["max_coarse"]:
        raise ValueError("max_refine cannot exceed max_coarse")
    if not joint["radii"] or not all(
        isinstance(r, (int, float)) and 2.0 <= r <= fft_cap for r in joint["radii"]
    ):
        raise ValueError("Proposal radii must lie within [2.0, fft_max_radius_px]")

    for field in ("snr", "arc_beams"):
        if not 0 < joint["weak_" + field] <= joint["high_" + field]:
            raise ValueError(f"Non-nested joint threshold: {field}")
    for field in ("flat_max", "clump_max"):
        if joint["high_" + field] > joint["weak_" + field]:
            raise ValueError(f"Non-nested competitor threshold: {field}")

    if not 0 <= proposals["overlap"] < proposals["tile_size"]:
        raise ValueError("Proposal overlap must lie in [0, tile_size)")

    for key, value in cfg["wall"]["weak"].items():
        high = cfg["wall"]["high"][key]
        if (
            not all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in (value, high)
            )
            or high < value
        ):
            raise ValueError(f"Non-nested wall threshold: {key}")
        if key in ("fraction", "retention") and high > 1:
            raise ValueError(f"Wall {key} cannot exceed 1.0")

    return copy.deepcopy(cfg)
