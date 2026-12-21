"""Replay a complete V7 fit checkpoint into an independent V8 output directory."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from threadpoolctl import threadpool_limits

from volcano.config import load_config, resolve_for_image
from volcano.detector import _assess_and_grade
from volcano.io import FitsImage
from volcano.pipeline import _CORE_FILES, export_catalog, read_context_window, search_windows
from volcano.scoring import proposal_failure
from volcano.storage import checkpoint_signature, dump_json, serializable
from volcano.validation import cavity_profile, reconstruct_fields


def _upgrade(tile, image, cfg):
    raw = None
    for fit in tile["candidates"]:
        # The previous stage kept only one local model per seed. Its measurements
        # are inputs, but its classifications and validation decisions are not.
        for key in list(fit):
            if key.startswith(("precision_", "quality_", "visual_")) or key in {
                "tier", "reason", "morphology_score", "alternative_model_summary",
                "original_high_wall_pass", "background_context_shift",
            }:
                fit.pop(key)
        if proposal_failure(fit, cfg):
            continue
        if raw is None:
            raw, origin = read_context_window(image, *tile["core_start"], cfg["detection"])
            if list(origin) != tile["origin"]:
                raise ValueError("Inconsistent context window")
        field, _ = reconstruct_fields(raw, fit, image.beam_fwhm_px)
        fit.update(cavity_profile(field, fit))
        _assess_and_grade(raw, fit, image.beam_fwhm_px, cfg)


def replay(source: Path, output: Path, *, render=True, config=None, workers=4):
    """Never write to the source. Resume only compatible replay measurements."""
    source = source.resolve(strict=True)
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("Choose an independent output directory")
    old = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    if old["method"] != "volcano_v7" or old["status"] != "complete":
        raise ValueError("Expected a completed V7 fit checkpoint")
    uri = (source / "state.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db, threadpool_limits(limits=1), \
            FitsImage(old["source_fits"], old["beam_arcsec"]) as image:
        sig = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if not sig or sig[0] != old["signature"]:
            raise ValueError("Checkpoint does not match its manifest")
        meta = image.metadata()
        cfg = resolve_for_image(config or load_config(), meta)
        for key in ("detection", "envelopes", "modulated_ring"):
            if cfg[key] != old["config"][key]:
                raise ValueError(f"Incompatible {key} settings")
        expected = search_windows(image.shape, cfg["detection"])
        if len(expected) != old["tiles_total"] or db.execute(
            "SELECT COUNT(*) FROM tiles"
        ).fetchone()[0] != len(expected):
            raise ValueError("Incomplete checkpoint")
        output.mkdir(parents=True, exist_ok=True)
        state = output / "state.sqlite"
        info = output / "manifest.json"
        provenance = dict(method="volcano_v8_replay", source_signature=sig[0],
                          config=cfg, tiles_total=len(expected))
        if workers < 1:
            raise ValueError("workers must be positive")
        provenance["signature"] = checkpoint_signature(
            image.path, provenance, [*_CORE_FILES, Path(__file__)]
        )
        if info.exists():
            prior = json.loads(info.read_text(encoding="utf8"))
            if any(prior.get(k) != v for k, v in provenance.items()):
                raise ValueError("Incompatible replay directory")
        elif any(output.iterdir()):
            raise ValueError("Choose an empty directory")
        base = meta | provenance
        dump_json(info, base | {"status": "replaying"})
        with closing(sqlite3.connect(state)) as target:
            target.execute("CREATE TABLE IF NOT EXISTS tiles (id INTEGER PRIMARY KEY, payload TEXT)")
            done = {i for i, in target.execute("SELECT id FROM tiles")}
            if not done.issubset(range(len(expected))):
                raise ValueError("Unexpected replay tile IDs")
            if len(done) < len(expected):
                for index, payload in db.execute("SELECT id,payload FROM tiles ORDER BY id"):
                    if index in done:
                        continue
                    tile = json.loads(payload)
                    if (tile["status"] == "error" or tile["tile_id"] != index or
                            (index, *tile["core_start"]) != expected[index]):
                        raise ValueError(f"Invalid window {index}")
                    _upgrade(tile, image, cfg)
                    target.execute("INSERT INTO tiles VALUES (?,?)",
                                   (index, json.dumps(serializable(tile), allow_nan=False)))
                    if index % 500 == 0:
                        target.commit()
                        print(f"Replay {index}/{len(expected)}", flush=True)
                target.commit()
            print("Exporting V8 catalogs", flush=True)
            report = export_catalog(target, image, output, cfg, render, workers)
            dump_json(info, base | report | dict(status="complete", tiles_completed=len(expected)))
            return report

