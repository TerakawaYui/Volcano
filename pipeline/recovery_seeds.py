"""Validate supplemental wall seeds and merge confirmed fits into the catalogue."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time

from imaging.fits_image import FitsImage
from pipeline.joint_search import export
from pipeline.recovery import init_worker, validate_tile
from pipeline.storage import dump_json, write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--fits", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base", type=Path)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = json.loads((a.source / "manifest.json").read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    seeds = json.loads(a.seeds.read_text(encoding="utf-8"))
    project = Path(__file__).parents[1]
    files = sorted(
        list((project / "filters").glob("*.py"))
        + list((project / "pipeline").glob("*.py"))
        + list((project / "imaging").glob("*.py"))
        + list((project / "settings").glob("*.py"))
    )
    stat = a.fits.stat()
    identity = json.dumps(
        dict(path=str(a.fits.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
        sort_keys=True,
    ).encode()
    signed = hashlib.sha256(
        a.seeds.read_bytes()
        + json.dumps(cfg, sort_keys=True).encode()
        + b"".join(f.read_bytes() for f in files)
        + identity
    ).hexdigest()
    bytile = defaultdict(list)
    for row in seeds:
        bytile[row["tile_id"]].append(row)
    with sqlite3.connect(a.output / "supplemental_validation.sqlite", timeout=60) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=60000")
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS validations (rank INTEGER PRIMARY KEY,tile_id INTEGER,payload TEXT,error TEXT)"
        )
        old = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if old and old[0] != signed:
            raise ValueError("Supplemental evidence changed; choose new output")
        db.execute("INSERT OR REPLACE INTO meta VALUES ('signature',?)", (signed,))
        db.commit()
        done = {i for i, in db.execute("SELECT rank FROM validations")}
        tasks = []
        for tid, rows in sorted(bytile.items()):
            items = [
                (r["rank"], i, r) for i, r in enumerate(rows) if r["rank"] not in done
            ]
            if items:
                tasks.append((tid, rows[0]["core_start"], items))
        print("supplemental seeds", len(seeds), "pending tiles", len(tasks), flush=True)
        with ProcessPoolExecutor(
            max_workers=a.workers,
            initializer=init_worker,
            initargs=(str(a.fits), cfg, str(a.source / "firstcheck/candidates.csv")),
        ) as pool:
            iterator = iter(tasks)
            active = {}
            for _ in range(min(2 * a.workers, len(tasks))):
                task = next(iterator)
                active[pool.submit(validate_tile, task)] = task[0]
            count = len(done)
            while active:
                f = next(as_completed(active))
                active.pop(f)
                tid, results = f.result()
                for rank, index, payload, error in results:
                    db.execute(
                        "INSERT OR REPLACE INTO validations VALUES (?,?,?,?)",
                        (rank, tid, json.dumps(payload, allow_nan=False), error),
                    )
                db.commit()
                count += len(results)
                if count % 10 < len(results) or not active:
                    print("supplemental validated", count, "/", len(seeds), flush=True)
                task = next(iterator, None)
                if task is not None:
                    active[pool.submit(validate_tile, task)] = task[0]
        saved = db.execute(
            "SELECT rank,tile_id,payload,error FROM validations ORDER BY rank"
        ).fetchall()
    public = []
    positive = []
    for rank, tid, payload, error in saved:
        row = json.loads(payload)
        if row:
            public.append(
                dict(
                    rank=rank,
                    tile_id=tid,
                    **{k: v for k, v in row.items() if not k.startswith("_")},
                    error=error or "",
                )
            )
            if row.get("recovery_validated") and row.get("precision_validated"):
                positive.append((rank, tid, row))
        elif error:
            public.append(dict(rank=rank, tile_id=tid, error=error))
    write_csv(a.output / "supplemental_validations.csv", public)
    dump_json(
        a.output / "supplemental_manifest.json",
        dict(
            source=str(a.source),
            seeds=str(a.seeds),
            signature=signed,
            attempted=len(saved),
            positive_fits=len(positive),
            errors=sum(bool(r[3]) for r in saved),
            reference_positions_used=False,
            elapsed_seconds=time.time() - started,
        ),
    )
    print("SUPPLEMENTAL COMPLETE", len(positive), "positive fits", flush=True)
    if not a.base:
        return
    base = json.loads((a.base / "manifest.json").read_text(encoding="utf-8-sig"))
    if base["status"] != "complete":
        raise ValueError("Base recovery must finish before merge")
    if a.output.resolve() in (a.base.resolve(), a.source.resolve()):
        raise ValueError("Merge output must be separate")
    with (
        sqlite3.connect(
            f"file:{a.base.as_posix()}/joint_state.sqlite?mode=ro", uri=True
        ) as src,
        sqlite3.connect(a.output / "joint_state.sqlite") as target,
    ):
        src.backup(target)
        for rank, tid, row in positive:
            tile = json.loads(
                target.execute(
                    "SELECT payload FROM tiles WHERE id=?", (tid,)
                ).fetchone()[0]
            )
            row["_recovery_rank"] = rank
            row["_recovery_candidate_id"] = "firstcheck-wall-" + str(rank - 1000000)
            tile["candidates"].append(row)
            target.execute(
                "UPDATE tiles SET payload=? WHERE id=?",
                (json.dumps(tile, allow_nan=False), tid),
            )
        target.commit()
        with FitsImage(a.fits) as image:
            report = export(target, image, a.output, cfg, False)
            metadata = image.metadata()
    (a.output / "firstcheck").mkdir(exist_ok=True)
    for name in ("candidates.csv", "scan_manifest.json"):
        shutil.copy2(a.source / "firstcheck" / name, a.output / "firstcheck" / name)
    dump_json(
        a.output / "configuration.json",
        dict(
            joint=cfg, recovery="original_pixel_spatial_holdout_plus_firstcheck_seeds"
        ),
    )
    dump_json(
        a.output / "manifest.json",
        metadata
        | base
        | dict(
            source_fits=str(a.fits),
            method="observed_wall_joint_v6_recovery_and_firstcheck",
            source_run=str(a.source),
            base_recovery=str(a.base),
            base_signature=base["signature"],
            supplemental_signature=signed,
            signature=hashlib.sha256((base["signature"] + signed).encode()).hexdigest(),
            supplemental_seeds=str(a.seeds),
            supplemental_positive_fits=len(positive),
            reference_positions_used=False,
            status="complete",
            elapsed_seconds=time.time() - started,
        )
        | report,
    )
    print("MERGED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
