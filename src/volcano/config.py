"""Configuration loading, validation, and beam-normalized scale resolution.

Maps to Paper Section 2.2 (Equation 1): all spatial scales are normalized to the
geometric-mean synthesized beam FWHM so the pipeline transfers across radio
continuum surveys without manual parameter retuning.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.json"
DEFAULT_BEAM_MAP_PATH = PACKAGE_ROOT / "configs" / "survey_beams.json"


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively update ``base`` with keys validated against the schema."""
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Configuration section '{key}' must be a mapping")
            _deep_merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str | Path | None = None) -> dict:
    """Load default V7 parameters, apply optional JSON overrides, and validate."""
    cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    if path is not None:
        override = json.loads(Path(path).read_text(encoding="utf-8"))
        _deep_merge(cfg, override)
    validate_config(cfg)
    return copy.deepcopy(cfg)


def validate_config(cfg: dict) -> None:
    """Verify internal consistency of tiling, radius, wall, and scoring bounds."""
    env = cfg["envelopes"]
    det = cfg["detection"]
    mod = cfg["modulated_ring"]
    scoring = cfg["scoring"]

    if not 0 <= env["overlap"] < env["tile_size"]:
        raise ValueError("envelopes.overlap must lie in [0, tile_size)")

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
        val = det[key]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"detection.{key} must be a positive integer")

    if not det["search_size"] <= det["context_size"] <= 512:
        raise ValueError("search_size and context_size must fit the 512x512 FFT grid")
    if (det["context_size"] - det["search_size"]) % 2 or det["stride"] > det[
        "search_size"
    ]:
        raise ValueError("Symmetric context halo and covering stride are required")

    fft_cap = float(det.get("fft_max_radius_px", 60.0))
    halo = (det["context_size"] - det["search_size"]) // 2
    if not (10.0 <= fft_cap <= 64.0 and math.ceil(1.8 * fft_cap) <= halo):
        raise ValueError("detection.fft_max_radius_px exceeds non-wrapping context halo")

    if det["max_refine"] > det["max_coarse"]:
        raise ValueError("detection.max_refine cannot exceed max_coarse")
    if not det["radii"] or not all(
        isinstance(r, (int, float)) and 2.0 <= r <= fft_cap for r in det["radii"]
    ):
        raise ValueError("detection.radii must lie within [2.0, fft_max_radius_px]")

    if (
        type(mod["max_per_window"]) is not int
        or not 1 <= mod["max_per_window"] <= det["max_refine"]
    ):
        raise ValueError("Invalid modulated_ring.max_per_window budget")
    for key in ("min_original_fraction", "min_original_weak_fraction", "min_cv_disk_gain"):
        if not isinstance(mod[key], (int, float)) or not 0 <= mod[key] <= 1:
            raise ValueError(f"Invalid modulated_ring.{key}")
    if not math.isfinite(mod["min_original_cavity"]) or mod["min_original_cavity"] < 0:
        raise ValueError("Invalid modulated_ring.min_original_cavity")

    for field in ("snr", "arc_beams"):
        if not 0 < scoring["weak_" + field] <= scoring["high_" + field]:
            raise ValueError(f"Non-nested scoring threshold: {field}")
    for field in ("flat_max", "clump_max"):
        if scoring["high_" + field] > scoring["weak_" + field]:
            raise ValueError(f"Non-nested scoring competitor threshold: {field}")
    if not 0 <= float(scoring["cv_min_gain"]) <= 1:
        raise ValueError("scoring.cv_min_gain must lie in [0, 1]")

    contrast = cfg["visual"]["faint_contrast_sigma"]
    if type(contrast) not in (int, float) or not math.isfinite(contrast) or contrast < 0:
        raise ValueError("visual.faint_contrast_sigma must be finite and nonnegative")

    shape = cfg["morphology"]
    for key, value in shape.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid morphology.{key}")
        if (
            key not in ("weak_beams", "weak_sigma", "clear_sigma", "clear_visibility")
            and value > 1
        ):
            raise ValueError(f"morphology.{key} must lie in [0, 1]")
    for field in ("arc", "coverage", "sigma", "ratio", "roughness_max", "mad_max"):
        weak, clear = shape["weak_" + field], shape["clear_" + field]
        if field.endswith("_max"):
            weak, clear = clear, weak
        if weak > clear:
            raise ValueError(f"Non-nested morphology threshold: {field}")

    for key, weak_val in cfg["wall"]["weak"].items():
        high_val = cfg["wall"]["high"][key]
        if (
            not all(
                isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                for v in (weak_val, high_val)
            )
            or high_val < weak_val
        ):
            raise ValueError(f"Non-nested wall threshold: {key}")
        if key in ("fraction", "retention") and high_val > 1:
            raise ValueError(f"Wall {key} cannot exceed 1.0")


def is_meerkat_galactic_plane(metadata: dict) -> bool:
    """Identify Galactic Plane MeerKAT mosaics (|b| <= 10 deg) for 1-arcmin alignment."""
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

    if obj.startswith(("lmc", "smc")) or "lmc" in parts or "smc" in parts:
        return False
    gal_b = metadata.get("center_gal_lat_deg")
    if isinstance(gal_b, (int, float)) and math.isfinite(gal_b) and abs(float(gal_b)) > 10.0:
        return False
    return True


def build_geometric_radii(
    r_min: float, r_max: float, base_radii: list[float]
) -> list[float]:
    """Generate a log-spaced matched-filter radius grid preserving baseline cadence."""
    r_min, r_max = float(r_min), float(r_max)
    if r_max <= r_min * 1.05:
        return [round(r_min, 3)]

    base = sorted(float(r) for r in base_radii)
    base_step = (
        (base[-1] / base[0]) ** (1.0 / max(1, len(base) - 1))
        if len(base) >= 2 and base[0] > 0
        else 1.18
    )
    n_steps = max(4, int(round(math.log(r_max / r_min) / math.log(base_step))) + 1)
    return [round(float(v), 3) for v in np.geomspace(r_min, r_max, n_steps)]


def target_seed_max_px(
    det_cfg: dict, metadata: dict, max_radius_arcsec: float | None = None
) -> tuple[float, str]:
    """Determine the maximum matched-filter seed radius in pixels for a FITS product."""
    fft_cap = float(det_cfg.get("fft_max_radius_px", 60.0))
    headroom = float(det_cfg.get("fit_headroom_factor", 1.06))
    safe_seed_cap = fft_cap / max(headroom, 1.0)

    px_arcsec = float(metadata["pixel_scale_arcsec"])
    beam_px = float(metadata["beam_fwhm_px"])
    ref_beam = float(det_cfg.get("reference_beam_px", 3.6363583471151304))
    base_max = float(max(det_cfg["radii"]))
    ratio = beam_px / ref_beam if det_cfg.get("scale_with_beam", True) else 1.0

    if max_radius_arcsec is not None:
        seed_max = float(max_radius_arcsec) / px_arcsec
        mode = "explicit_arcsec"
    elif is_meerkat_galactic_plane(metadata) and det_cfg.get("meerkat_max_radius_arcsec"):
        seed_max = float(det_cfg["meerkat_max_radius_arcsec"]) / px_arcsec
        mode = "meerkat_catalog_arcsec"
    else:
        seed_max = base_max * ratio
        mode = "beam_scaled"

    return min(seed_max, safe_seed_cap), mode


def resolve_for_image(
    config: dict, metadata: dict, max_radius_arcsec: float | None = None
) -> dict:
    """Resolve beam-scaled envelope and detection parameters for a specific FITS image."""
    resolved = copy.deepcopy(config)
    beam_px = float(metadata["beam_fwhm_px"])

    # 1. Resolve matched-filter & fitting radii
    det = resolved["detection"]
    ref_beam = float(det.get("reference_beam_px", 3.6363583471151304))
    ratio = beam_px / ref_beam if det.get("scale_with_beam", True) else 1.0

    base_min = float(min(det["radii"]))
    r_min = max(2.4, base_min * ratio)
    r_seed_max, scale_mode = target_seed_max_px(det, metadata, max_radius_arcsec)
    r_seed_max = max(r_seed_max, r_min * 1.15)

    fft_cap = float(det.get("fft_max_radius_px", 60.0))
    headroom = float(det.get("fit_headroom_factor", 1.06))
    det["radii"] = build_geometric_radii(r_min, r_seed_max, config["detection"]["radii"])
    det["max_radius_px"] = round(min(fft_cap, r_seed_max * headroom), 4)
    det["scale_mode"] = scale_mode

    # 2. Resolve envelope-scan tile sizes and radius bounds
    env = resolved["envelopes"]
    if env.pop("scale_with_beam", False):
        env_ratio = beam_px / float(env["reference_beam_px"])
        for key in ("proposal_sigma", "fragment_sigma", "radius_min", "radius_max"):
            env[key] *= env_ratio
        for key in ("tile_size", "overlap", "fragment_closing_px"):
            env[key] = max(1, round(env[key] * env_ratio))
        for key in ("area_min", "area_max"):
            env[key] = max(1, round(env[key] * env_ratio**2))

    needed_outer = r_seed_max * headroom + 0.6 * beam_px
    if needed_outer > env["radius_max"]:
        env["radius_max"] = round(needed_outer, 4)
        env["area_max"] = max(
            env["area_max"], int(math.ceil(math.pi * (needed_outer + 1.5) ** 2))
        )
        min_overlap = int(math.ceil(2.0 * needed_outer + 8.0))
        if env["overlap"] < min_overlap:
            env["overlap"] = min_overlap
            env["tile_size"] = max(env["tile_size"], 2 * min_overlap)

    return resolved


def resolve_beam_override(
    source: str | Path,
    overrides: dict | str | Path | None = None,
    root: str | Path | None = None,
) -> dict | None:
    """Look up a verified beam FWHM override in ``survey_beams.json``."""
    source = Path(source).resolve(strict=True)
    if overrides is None:
        overrides = (
            json.loads(DEFAULT_BEAM_MAP_PATH.read_text(encoding="utf-8"))
            if DEFAULT_BEAM_MAP_PATH.exists()
            else {}
        )
    elif isinstance(overrides, (str, Path)):
        overrides = json.loads(Path(overrides).read_text(encoding="utf-8"))

    override = None
    if root is not None:
        try:
            relative = source.relative_to(Path(root).resolve(strict=True))
            override = overrides.get(str(relative))
        except ValueError:
            override = None

    if override is None:
        override = overrides.get(source.name)

    if override is None:
        source_posix = source.as_posix().casefold()
        matches = [
            key
            for key in overrides
            if source_posix.endswith("/" + key.replace("\\", "/").casefold())
        ]
        if matches:
            override = overrides[max(matches, key=len)]

    if override and (not override.get("source") or not override.get("beam_arcsec")):
        raise ValueError(
            f"Beam override must define both 'beam_arcsec' and 'source': {source}"
        )
    return override
