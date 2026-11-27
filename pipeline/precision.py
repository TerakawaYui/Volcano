"""Re-evaluate cached candidate fits under current wall and spatial holdout criteria."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback

from threadpoolctl import threadpool_limits

from filters.precision import base_grade, reassess_candidate
from imaging.fits_image import FitsImage
from pipeline.joint_search import export, read_window, records
from pipeline.storage import dump_json, serializable, write_csv

_image = None
_cfg = None


def init(fits, cfg):
    global _image, _cfg
    threadpool_limits(1)
    _image = FitsImage(fits)
    _cfg = cfg


def assess(task):
    tid, core, items = task
    raw, origin = read_window(_image, *core, _cfg)
    out = []
    for rank, index, old in items:
        row = copy.deepcopy(old)
        oldgrade = base_grade(row, _cfg)
        row.update(
            previous_tier=oldgrade["tier"],
            previous_wall_fraction=row["wall_fraction"],
            previous_original_wall_fraction=row["original_wall_fraction"],
            precision_checked=True,
            precision_version="center_safe_nonring_v1",
        )
        try:
            reassess_candidate(raw, row, _image.beam_fwhm_px, _cfg)
            out.append((rank, index, serializable(row), None))
        except Exception as e:
            row.update(
                tier="unconfirmed_result",
                precision_validated=False,
                precision_control_error=repr(e),
                precision_failures=["control_error"],
            )
            out.append(
                (
                    rank,
                    index,
                    serializable(row),
                    repr(e) + traceback.format_exc(limit=4),
                )
            )
    return tid, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    source = a.source.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if source == out:
        raise ValueError("Use a new output directory")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    started = time.time()
    root = Path(__file__).parents[1]
    files = sorted(
        list((root / "filters").glob("*.py"))
        + list((root / "pipeline").glob("*.py"))
        + list((root / "imaging").glob("*.py"))
    )
    stat = a.fits.stat()
    signed = hashlib.sha256(
        b"".join(f.read_bytes() for f in files)
        + (source / "manifest.json").read_bytes()
        + json.dumps(
            dict(
                fits=str(a.fits.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    with sqlite3.connect(out / "precision_state.sqlite", timeout=60) as state:
        state.execute("PRAGMA journal_mode=WAL")
        state.execute("PRAGMA busy_timeout=60000")
        state.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)"
        )
        state.execute(
            "CREATE TABLE IF NOT EXISTS tiles (id INTEGER PRIMARY KEY,payload TEXT)"
        )
        old = state.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if old and old[0] != signed:
            raise ValueError("Precision source/image/code changed; use new output")
        state.execute("INSERT OR REPLACE INTO meta VALUES ('signature',?)", (signed,))
        state.commit()
        done = {i for i, in state.execute("SELECT id FROM tiles")}
        tasks = []
        total = 0
        with sqlite3.connect(
            f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
        ) as src:
            for (payload,) in src.execute("SELECT payload FROM tiles ORDER BY id"):
                tile = json.loads(payload)
                items = []
                for meta in records(tile, cfg):
                    if meta["tier"] != "excluded":
                        items.append(
                            (
                                meta["rank"],
                                meta["local_candidate_index"],
                                tile["candidates"][meta["local_candidate_index"]],
                            )
                        )
                total += len(items)
                if items and tile["tile_id"] not in done:
                    tasks.append((tile["tile_id"], tile["core_start"], items))
        print("precision accepted fits", total, "pending tiles", len(tasks), flush=True)
        with ProcessPoolExecutor(
            max_workers=a.workers, initializer=init, initargs=(str(a.fits), cfg)
        ) as pool:
            it = iter(tasks)
            active = {}
            for _ in range(min(2 * a.workers, len(tasks))):
                t = next(it)
                active[pool.submit(assess, t)] = t[0]
            n = 0
            while active:
                f = next(as_completed(active))
                active.pop(f)
                tid, rows = f.result()
                state.execute(
                    "INSERT OR REPLACE INTO tiles VALUES (?,?)",
                    (tid, json.dumps(rows, allow_nan=False)),
                )
                state.commit()
                n += len(rows)
                if n % 100 < len(rows) or not active:
                    print(
                        "precision reassessed",
                        n,
                        "/",
                        total,
                        "seconds",
                        round(time.time() - started),
                        flush=True,
                    )
                dump_json(
                    out / "progress.json",
                    dict(
                        stage="precision_reassessment",
                        current_attempt_completed=n,
                        total=total,
                        elapsed_seconds=time.time() - started,
                    ),
                )
                t = next(it, None)
                if t is not None:
                    active[pool.submit(assess, t)] = t[0]
        changes = state.execute("SELECT id,payload FROM tiles ORDER BY id").fetchall()
    public = []
    errors = 0
    with (
        sqlite3.connect(
            f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
        ) as src,
        sqlite3.connect(out / "joint_state.sqlite") as target,
    ):
        src.backup(target)
        for tid, payload in changes:
            tile = json.loads(
                target.execute(
                    "SELECT payload FROM tiles WHERE id=?", (tid,)
                ).fetchone()[0]
            )
            for rank, index, row, error in json.loads(payload):
                tile["candidates"][index] = row
                errors += bool(error)
                public.append(
                    dict(
                        rank=rank,
                        tile_id=tid,
                        local_candidate_index=index,
                        **{k: v for k, v in row.items() if not k.startswith("_")},
                        error=error or "",
                    )
                )
            target.execute(
                "UPDATE tiles SET payload=? WHERE id=?",
                (json.dumps(tile, allow_nan=False), tid),
            )
        target.commit()
        write_csv(out / "precision_assessments.csv", public)
        with FitsImage(a.fits) as image:
            report = export(target, image, out, cfg, not a.no_figures)
            metadata = image.metadata()
    (out / "firstcheck").mkdir(exist_ok=True)
    for name in ("candidates.csv", "scan_manifest.json"):
        shutil.copy2(source / "firstcheck" / name, out / "firstcheck" / name)
    dump_json(
        out / "configuration.json",
        dict(joint=cfg, precision_guard="center_safe_nonring_v1", signature=signed),
    )
    dump_json(
        out / "manifest.json",
        metadata
        | dict(
            method="observed_wall_joint_v6_precision",
            source_run=str(source),
            source_signature=manifest["signature"],
            config=cfg,
            signature=signed,
            reference_positions_used=False,
            manual_labels_used=False,
            status="complete" if not errors else "complete_with_errors",
            precision_assessed=len(public),
            precision_errors=errors,
            elapsed_seconds=time.time() - started,
        )
        | report,
    )
    print("PRECISION COMPLETE", json.dumps(report), "errors", errors, flush=True)


if __name__ == "__main__":
    main()
