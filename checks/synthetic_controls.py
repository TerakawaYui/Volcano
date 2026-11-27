"""Synthetic positive/negative morphology controls and centre-safe wall regression test."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filters.joint_model import (
    background_maps,
    shell_template,
    spectrum_from_background,
)
from filters.precision import compare_nonring, precision_grade
from filters.recovery import validate_original
from filters.wall import measure_wall
from settings import load_config

threadpool_limits(1)
base = load_config()
cfg = base["joint"] | dict(wall=base["wall"])
cfg["mesh"] = 32
beam = 3.636358347
Y, X = np.indices((128, 128))
rho = np.hypot(X - 64.0, Y - 64.0)
results = []


class Envelope:
    def matches(self, *args, **kwargs):
        return True


for kind in [
    "ring",
    "modulated_ring",
    "disk",
    "gaussian",
    "ridge",
    "two_extended_blobs",
    "noise",
]:
    for seed in [41, 83]:
        rng = np.random.default_rng(seed)
        noise = gaussian_filter(rng.normal(size=X.shape), beam / 2.35482)
        noise /= noise.std()
        signal = np.zeros(X.shape)
        if kind in ("ring", "modulated_ring"):
            signal = 12 * shell_template(
                X,
                Y,
                64.0,
                64.0,
                9.0,
                0.0,
                0.0,
                1.8,
                beam,
                modulation=(0.65, 0.2) if kind == "modulated_ring" else None,
            )
        if kind == "disk":
            signal = 12 * gaussian_filter((rho < 9.0).astype(float), beam / 2.35482)
        if kind == "gaussian":
            signal = 12 * np.exp(-0.5 * (rho / 3.0) ** 2)
        if kind == "ridge":
            signal = 12 * np.exp(
                -0.5 * ((X - 64.0) / 12.0) ** 2 - 0.5 * ((Y - 64.0) / 2.0) ** 2
            )
        if kind == "two_extended_blobs":
            signal = 12 * np.exp(
                -0.5 * ((X - 59.0) / 3.0) ** 2 - 0.5 * ((Y - 62.0) / 2.0) ** 2
            ) + 10 * np.exp(
                -0.5 * ((X - 69.0) / 2.0) ** 2 - 0.5 * ((Y - 68.0) / 3.0) ** 2
            )
        raw = noise + signal
        b, s, z, em, good = background_maps(raw, beam, cfg)
        power = spectrum_from_background(z, good, beam)
        row = dict(
            _seed=dict(
                x=64.0,
                y=64.0,
                r=9.0,
                width=1.8,
                proposal_score=10.0,
                branch="synthetic",
            ),
            _parameters=[64.0, 64.0, 9.0, 0.0, 0.0, 1.8],
        )
        fit = validate_original(
            raw, b, s, em, row, beam, power, cfg, Envelope(), (0, 0)
        )
        if fit:
            fit.update(compare_nonring(raw, fit, beam, cfg))
            decision = precision_grade(fit, cfg)
        else:
            decision = dict(tier="excluded", precision_failures=["no_fit"])
        result = dict(
            kind=kind,
            seed=seed,
            tier=decision["tier"],
            failures=decision.get("precision_failures", []),
            disk_gain=fit.get("precision_cv_disk_gain") if fit else None,
            blob_gain=fit.get("precision_cv_blob_gain") if fit else None,
        )
        print(json.dumps(result), flush=True)
        results.append(result)
assert all(
    r["tier"] == "result" for r in results if r["kind"] in ("ring", "modulated_ring")
)
assert all(
    r["tier"] != "result"
    for r in results
    if r["kind"] not in ("ring", "modulated_ring")
)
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
wall = measure_wall(10 * np.exp(-0.5 * (rho / 2.5) ** 2), row, beam)
assert (
    wall["wall_fraction"] == 0
    and wall["wall_inner_drop"] <= 0
    and wall["wall_inward_clipped_fraction"] > 0
)
p = Path(__file__).parent
(p / "precision_synthetic_controls.json").write_text(
    json.dumps(dict(cases=results, center_crossing_test=wall), indent=2),
    encoding="utf-8",
)
print("PASS 4 ring controls, 10 non-ring controls, centre-crossing geometry regression")
