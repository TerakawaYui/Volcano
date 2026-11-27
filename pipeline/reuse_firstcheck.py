"""Validation and import of an existing `FirstCheck` envelope scan."""

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

from imaging.fits_image import FitsImage
from pipeline.scan import resolved_proposals
from pipeline.storage import dump_json


def reuse_firstcheck(
    source, output, fits_path, config, beam_arcsec=None, max_radius_arcsec=None
):
    """Verify WCS, beam scale, and proposal configuration before copying `candidates.csv`."""
    source = Path(source).resolve(strict=True)
    source = source.parent if source.is_file() else source
    output = Path(output).resolve()
    if source == output:
        raise ValueError("Specify the source FirstCheck directory rather than the output path")

    catalogue = source / "candidates.csv"
    manifest_path = source / "scan_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (
        previous.get("status") != "complete"
        or previous.get("region") is not None
        or previous.get("regions") is not None
    ):
        raise ValueError("Source FirstCheck must be a completed full-image scan")

    data = catalogue.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    with catalogue.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    required = {
        "center_x",
        "center_y",
        "radius_px",
        "candidate_id",
        "gal_lon_deg",
        "gal_lat_deg",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Missing required columns in FirstCheck candidates.csv")
    if len(rows) != previous.get("candidates"):
        raise ValueError("FirstCheck row count does not match scan_manifest.json")
    if len({r["candidate_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate_id entries in FirstCheck")

    with FitsImage(fits_path, beam_arcsec) as image:
        metadata = image.metadata()
        resolved = resolved_proposals(
            config["proposals"],
            image.beam_fwhm_px,
            metadata=metadata,
            joint_cfg=config.get("joint"),
            max_radius_arcsec=max_radius_arcsec,
        )
        if set(resolved) != set(previous["config"]):
            raise ValueError("FirstCheck proposal configuration keys differ")
        for key, value in resolved.items():
            saved = previous["config"][key]
            if isinstance(value, (int, float)):
                if not math.isclose(value, saved, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"FirstCheck proposal parameter changed: {key}")
            elif value != saved:
                raise ValueError(f"FirstCheck proposal parameter changed: {key}")

        for key in (
            "image_shape",
            "hdu_index",
            "nonspatial_indices",
            "bunit",
            "bscale",
            "bzero",
            "blank",
        ):
            if metadata[key] != previous[key]:
                raise ValueError(f"FirstCheck image metadata mismatch: {key}")

        for key in (
            "pixel_scale_arcsec",
            "beam_major_arcsec",
            "beam_minor_arcsec",
            "beam_pa_deg",
        ):
            if not math.isclose(
                metadata[key], previous[key], rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(f"FirstCheck pixel/beam scale mismatch: {key}")

        x = np.array([float(r["center_x"]) for r in rows])
        y = np.array([float(r["center_y"]) for r in rows])
        radius = np.array([float(r["radius_px"]) for r in rows])
        if not (
            np.isfinite(x).all()
            and np.isfinite(y).all()
            and np.isfinite(radius).all()
            and (radius > 0).all()
            and (x >= 0).all()
            and (y >= 0).all()
            and (x < image.shape[1]).all()
            and (y < image.shape[0]).all()
        ):
            raise ValueError("Invalid pixel coordinates in FirstCheck")

        lon, lat = image.galactic(x, y)
        oldlon = np.array([float(r["gal_lon_deg"]) for r in rows])
        oldlat = np.array([float(r["gal_lat_deg"]) for r in rows])
        separation = (
            np.hypot(
                ((lon - oldlon + 180) % 360 - 180) * np.cos(np.deg2rad(lat)),
                lat - oldlat,
            )
            * 3600.0
        )
        if not np.isfinite(separation).all() or separation.max() > 0.05:
            raise ValueError("FirstCheck Galactic coordinates do not match FITS WCS")

    identity = dict(
        source_directory=str(source),
        candidates_sha256=digest,
        source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        candidates=len(rows),
    )
    signed = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
        + json.dumps(resolved, sort_keys=True).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()

    output.mkdir(parents=True, exist_ok=True)
    if (output / "candidates.csv").exists() and hashlib.sha256(
        (output / "candidates.csv").read_bytes()
    ).hexdigest() != digest:
        raise ValueError("Existing FirstCheck in output differs; specify a new directory")
    if not (output / "candidates.csv").exists():
        shutil.copy2(catalogue, output / "candidates.csv")

    dump_json(
        output / "scan_manifest.json",
        metadata
        | dict(
            status="complete",
            signature=signed,
            source_signature=previous.get("signature"),
            source_firstcheck=identity,
            config=resolved,
            region=None,
            regions=None,
            candidates=len(rows),
            candidate_origin="explicitly_reused_blind_firstcheck",
            scan_state_reused=False,
            later_fit_cache_used=False,
            wcs_max_separation_arcsec=float(separation.max()),
            wcs_checked_candidates=len(rows),
            initial_scan_brightness_hash_available=False,
        ),
    )
    print(
        f"FirstCheck reused: {len(rows)} envelopes verified (SHA256 {digest[:12]}...)",
        flush=True,
    )
    return output / "candidates.csv", identity
