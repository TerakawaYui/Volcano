"""Supplemental circular-wall seed screening across `FirstCheck` envelopes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from threadpoolctl import threadpool_limits

from filters.joint_model import clipped_stats
from filters.wall import longest_run
from imaging.fits_image import FitsImage
from pipeline.joint_search import deduplicate, read_window
from pipeline.storage import dump_json, read_csv, serializable, write_csv

_image = None
_cfg = None
_grid = None


def init(fits, cfg, grid_path):
    global _image, _cfg, _grid
    threadpool_limits(1)
    _image = FitsImage(fits)
    _cfg = cfg
    _grid = np.load(grid_path)


def prepare_grid(fits, cfg, destination):
    if destination.exists():
        return
    with FitsImage(fits) as image:
        step = cfg["mesh"]
        ny = math.ceil(image.shape[0] / step)
        nx = math.ceil(image.shape[1] / step)
        grid = np.full((2, ny, nx), np.nan)
        for iy in range(ny):
            for ix in range(nx):
                raw = image.read(
                    ix * step,
                    iy * step,
                    min((ix + 1) * step, image.shape[1]),
                    min((iy + 1) * step, image.shape[0]),
                )
                grid[:, iy, ix] = clipped_stats(raw)
            if iy % 40 == 0:
                print("proposal background grid", iy, "/", ny, flush=True)
        valid = np.isfinite(grid).all(axis=0) & (grid[1] > 0)
        if not valid.any():
            raise ValueError("No finite proposal background")
        nearest = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        for k in range(2):
            grid[k] = grid[k][tuple(nearest)]
        np.save(destination, grid)


def screen(task):
    tile_id, cx, cy, envelopes = task
    raw, origin = read_window(_image, cx, cy, _cfg)
    beam = _image.beam_fwhm_px
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    cs = np.cos(theta)
    sn = np.sin(theta)
    out = []
    wcfg = _cfg["wall"]["weak"]
    for envelope in envelopes:
        x = float(envelope["center_x"]) - origin[0]
        y = float(envelope["center_y"]) - origin[1]
        r0 = float(envelope["radius_px"])
        best = None
        for factor in (0.5, 0.72, 1.0):
            r = r0 * factor
            if not 2.7 <= r <= 32.0:
                continue
            width = max(0.5, 0.15 * r)
            d = max(0.85 * beam, min(1.5 * beam, 1.5 * width))
            radii = np.array([max(0.0, r - d), r, r + d])
            sy = y + radii[:, None] * sn
            sx = x + radii[:, None] * cs
            observed = map_coordinates(
                raw, [sy, sx], order=1, mode="constant", cval=np.nan
            )
            gridcoords = [
                (sy + origin[1] + 0.5) / _cfg["mesh"] - 0.5,
                (sx + origin[0] + 0.5) / _cfg["mesh"] - 0.5,
            ]
            level = map_coordinates(_grid[0], gridcoords, order=1, mode="nearest")
            scatter = map_coordinates(_grid[1], gridcoords, order=1, mode="nearest")
            values = (observed - level) / scatter
            inner, wall, outer = values
            finite = np.isfinite(values).all(axis=0)
            if finite.mean() < 0.9:
                continue
            good = (
                finite & (wall >= 1.0) & (wall - inner >= 0.25) & (wall - outer >= 0.5)
            )
            fraction = float(good.mean())
            run = longest_run(good) / 48 * 2 * np.pi * r / beam
            inner_drop = float(np.nanmedian(wall - inner))
            outer_drop = float(np.nanmedian(wall - outer))
            peak = float(np.nanmedian(wall))
            if not (
                fraction >= wcfg["fraction"]
                and run >= wcfg["run_beams"]
                and peak >= wcfg["peak"]
                and inner_drop >= wcfg["inner_drop"]
                and outer_drop >= wcfg["outer_drop"]
            ):
                continue
            merit = min(inner_drop, outer_drop) * math.sqrt(max(run, 0.0))
            row = dict(
                rank=1000000 + int(envelope["rank"]),
                candidate_id="firstcheck-wall-" + envelope["candidate_id"],
                tier="unconfirmed_result",
                fitted_center_x=x + origin[0],
                fitted_center_y=y + origin[1],
                r=r,
                shell_snr=merit,
                tile_id=tile_id,
                core_start=[cx, cy],
                origin=list(origin),
                _seed=dict(
                    x=x,
                    y=y,
                    r=r,
                    width=width,
                    proposal_score=merit,
                    branch="firstcheck_original_wall",
                ),
                _parameters=[x, y, r, 0.0, 0.0, width],
                original_screen_fraction=fraction,
                original_screen_run_beams=run,
            )
            if best is None or merit > best["shell_snr"]:
                best = row
        if best is not None:
            out.append(best)
    return tile_id, serializable(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.source / "manifest.json").read_text(encoding="utf-8-sig"))[
        "config"
    ]
    envelopes = read_csv(a.source / "firstcheck/candidates.csv")
    bytile = defaultdict(list)
    with FitsImage(a.fits) as im:
        shape = im.shape
        beam = im.beam_fwhm_px
    nx = math.ceil(shape[1] / cfg["stride"])
    for e in envelopes:
        ix = int(float(e["center_x"])) // cfg["stride"]
        iy = int(float(e["center_y"])) // cfg["stride"]
        bytile[(iy * nx + ix, ix * cfg["stride"], iy * cfg["stride"])].append(e)
    started = time.time()
    grid_path = a.output / "proposal_background_grid.npy"
    prepare_grid(a.fits, cfg, grid_path)
    stat = a.fits.stat()
    identity = json.dumps(
        dict(path=str(a.fits.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
        sort_keys=True,
    ).encode()
    signature = hashlib.sha256(
        Path(__file__).read_bytes()
        + json.dumps(cfg, sort_keys=True).encode()
        + (a.source / "firstcheck/candidates.csv").read_bytes()
        + identity
    ).hexdigest()
    dump_json(
        a.output / "screen_manifest.json",
        dict(
            signature=signature,
            source=str(a.source),
            reference_positions_used=False,
            proposal_only=True,
            grid_method="global_clipped_mesh_for_proposal_only",
            config=cfg,
        ),
    )
    with sqlite3.connect(a.output / "firstcheck_wall_screen.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)")
        saved = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if saved and saved[0] != signature:
            raise ValueError("Screen source/code changed; use new directory")
        db.execute("INSERT OR REPLACE INTO meta VALUES ('signature',?)", (signature,))
        db.commit()
        db.execute(
            "CREATE TABLE IF NOT EXISTS tiles (id INTEGER PRIMARY KEY,payload TEXT)"
        )
        done = {i for i, in db.execute("SELECT id FROM tiles")}
        tasks = [(*k, v) for k, v in sorted(bytile.items()) if k[0] not in done]
        print(
            "initial envelopes", len(envelopes), "screen tiles", len(tasks), flush=True
        )
        with ProcessPoolExecutor(
            max_workers=a.workers,
            initializer=init,
            initargs=(str(a.fits), cfg, str(grid_path)),
        ) as pool:
            it = iter(tasks)
            active = {}
            for _ in range(min(2 * a.workers, len(tasks))):
                t = next(it)
                active[pool.submit(screen, t)] = t[0]
            count = len(done)
            while active:
                f = next(as_completed(active))
                active.pop(f)
                tid, rows = f.result()
                db.execute(
                    "INSERT OR REPLACE INTO tiles VALUES (?,?)", (tid, json.dumps(rows))
                )
                db.commit()
                count += 1
                if count % 100 == 0:
                    print(
                        f"firstcheck wall screen {count}/{len(bytile)}; {time.time()-started:.0f}s",
                        flush=True,
                    )
                t = next(it, None)
                if t is not None:
                    active[pool.submit(screen, t)] = t[0]
        rows = [
            r
            for payload, in db.execute("SELECT payload FROM tiles ORDER BY id")
            for r in json.loads(payload)
        ]
        selected, _ = deduplicate(rows, beam)
        dump_json(a.output / "firstcheck_wall_seeds.json", selected)
        write_csv(
            a.output / "firstcheck_wall_seeds.csv",
            [{k: v for k, v in r.items() if not k.startswith("_")} for r in selected],
        )
        print(
            "SCREEN COMPLETE",
            len(rows),
            "screen positive;",
            len(selected),
            "unique proposals; none are confirmed yet",
            flush=True,
        )


if __name__ == "__main__":
    main()
