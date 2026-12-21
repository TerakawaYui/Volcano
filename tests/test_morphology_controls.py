"""Synthetic morphology positive/negative controls and center-safe wall regression test.

Run directly (`python tests/test_morphology_controls.py`) or with `pytest`.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from volcano.config import load_config
from volcano.detector import detect_window
from volcano.seeding import EnvelopeIndex, deduplicate_envelopes, scan_envelope_tile
from volcano.templates import FWHM_TO_SIGMA, shell_template
from volcano.validation import measure_wall


def _make_single_source_window(kind: str, seed: int, beam: float = 3.636358347) -> np.ndarray:
    shape = (384, 384)
    rng = np.random.default_rng(seed)
    sigma_b = beam / FWHM_TO_SIGMA
    yy, xx = np.indices(shape, dtype=float)
    cx, cy = 192.0, 192.0
    rho = np.hypot(xx - cx, yy - cy)

    noise = gaussian_filter(rng.normal(size=shape), sigma_b)
    noise /= noise.std()
    signal = np.zeros(shape, dtype=float)

    if kind in ("ring", "modulated_ring"):
        signal = 14.0 * shell_template(
            xx,
            yy,
            cx,
            cy,
            9.5,
            0.0,
            0.0,
            1.7,
            beam,
            modulation=(0.60, 0.25) if kind == "modulated_ring" else None,
        )
    elif kind == "disk":
        disk = gaussian_filter((rho < 9.5).astype(float), sigma_b)
        signal = 14.0 * disk / max(float(disk.max()), 1e-12)
    elif kind == "gaussian":
        signal = 14.0 * np.exp(-0.5 * (rho / 3.0) ** 2)
    elif kind == "ridge":
        signal = 14.0 * np.exp(
            -0.5 * ((xx - cx) / 12.0) ** 2 - 0.5 * ((yy - cy) / 2.0) ** 2
        )
    elif kind == "two_extended_blobs":
        signal = 14.0 * np.exp(
            -0.5 * ((xx - (cx - 5.0)) / 3.0) ** 2 - 0.5 * ((yy - (cy - 2.0)) / 2.0) ** 2
        ) + 12.0 * np.exp(
            -0.5 * ((xx - (cx + 5.0)) / 2.0) ** 2 - 0.5 * ((yy - (cy + 4.0)) / 3.0) ** 2
        )
    return (noise + signal).astype(np.float32)


def test_center_crossing_guard() -> None:
    """Compact rings must never cross the origin when sampling inward normals."""
    beam = 3.636358347
    yy, xx = np.indices((128, 128), dtype=float)
    rho = np.hypot(xx - 64.0, yy - 64.0)
    row = dict(
        x=64.0,
        y=64.0,
        r=2.35,
        e1=0.0,
        e2=0.0,
        major=2.35,
        width=1.8,
        noise=1.0,
        _origin=[0, 0],
        _model_shape=[128, 128],
        _seed=dict(x=64.0, y=64.0, r=2.35),
        _outside_background_beta=[0.0, 0.0, 0.0],
        background_outer=12.0,
        _joint_background_beta=[0.0, 0.0, 0.0],
        _coefficients=[10.0],
        _source_positions=[],
        support_mode="full",
        phase=0.0,
        arc_angle=0.0,
    )
    wall = measure_wall(10.0 * np.exp(-0.5 * (rho / 2.5) ** 2), row, beam)
    assert wall["wall_fraction"] == 0.0
    assert wall["wall_inner_drop"] <= 0.0
    assert wall["wall_inward_clipped_fraction"] > 0.0


def test_synthetic_positive_and_negative_controls() -> None:
    """Verify rings pass into primary results while non-ring morphologies are rejected."""
    threadpool_limits(1)
    cfg = load_config()
    beam = 3.636358347

    for kind in ("ring", "modulated_ring", "disk", "gaussian", "ridge", "two_extended_blobs", "noise"):
        raw = _make_single_source_window(kind, seed=41, beam=beam)
        envelopes = deduplicate_envelopes(
            scan_envelope_tile(raw, 0, 0, cfg["envelopes"]), cfg["envelopes"]
        )
        index = EnvelopeIndex([c.row() for c in envelopes])
        out = detect_window(raw, beam, cfg, index, origin=(0, 0))
        confirmed = [c for c in out["candidates"] if c["tier"] == "result"]
        for row in confirmed:
            assert row["detection_passed"]
            assert row["visual_class"] in ("clear", "tentative")
        if kind in ("ring", "modulated_ring"):
            assert len(confirmed) >= 1, f"Expected ring detection for {kind}"
        else:
            assert len(confirmed) == 0, f"Unexpected false positive for {kind}: {confirmed}"


if __name__ == "__main__":
    test_center_crossing_guard()
    test_synthetic_positive_and_negative_controls()
    print("PASS: center-crossing guard + positive/negative morphology controls")
