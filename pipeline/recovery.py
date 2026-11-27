"""Batch spatial-holdout full-ring refitting on cached unconfirmed candidates."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback

from threadpoolctl import threadpool_limits

from filters.joint_model import background_maps, spectrum_from_background
from filters.proposals import EnvelopeIndex
from filters.recovery import validate_original
from imaging.fits_image import FitsImage
from pipeline.joint_search import deduplicate, export, read_window, records
from pipeline.storage import dump_json, read_csv, serializable, write_csv

_image = None
_cfg = None
_env = None


def init_worker(fits, cfg, envelopes):
    global _image, _cfg, _env
    threadpool_limits(1)
    _image = FitsImage(fits)
    _cfg = cfg
    _env = EnvelopeIndex(read_csv(envelopes))


def validate_tile(task):
    tile_id, core, items = task
    raw, origin = read_window(_image, *core, _cfg)
    b, s, z, emission, good = background_maps(raw, _image.beam_fwhm_px, _cfg)
    power = spectrum_from_background(z, good, _image.beam_fwhm_px)
    result = []
    for rank, index, row in items:
        try:
            tested = validate_original(
                raw, b, s, emission, row, _image.beam_fwhm_px, power, _cfg, _env, origin
            )
            result.append((rank, index, serializable(tested), None))
        except Exception as exc:
            result.append(
                (rank, index, None, repr(exc) + traceback.format_exc(limit=3))
            )
    return tile_id, result


def plan(source, cfg, beam):
    possible = []
    with sqlite3.connect(
        f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
    ) as db:
        for (payload,) in db.execute("SELECT payload FROM tiles ORDER BY id"):
            tile = json.loads(payload)
            for row in records(tile, cfg):
                if row["tier"] == "result":
                    possible.append(row)
                    continue
                # Pre-screen unconfirmed candidates with preliminary radial wall contrast
                if row["tier"] == "unconfirmed_result" or (
                    row.get("envelope_supported")
                    and row.get("shell_snr", 0) >= 2 * cfg["proposal_floor"]
                    and row.get("original_wall_fraction", 0)
                    >= cfg["wall"]["weak"]["fraction"]
                    and row.get("original_wall_inner_drop", 0) >= 0.25
                    and row.get("wall_fraction", 0) >= cfg["wall"]["weak"]["fraction"]
                    and row.get("wall_context_contrast", 0)
                    >= cfg["wall"]["weak"]["context_contrast"]
                ):
                    possible.append(row)
    selected, _ = deduplicate(possible, beam)
    return sorted(
        [r for r in selected if r["tier"] != "result"], key=lambda r: r["rank"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.output.resolve()
    if source == out:
        raise ValueError("Use a separate output; source cache is immutable")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    cfg = manifest["config"]
    started = time.time()
    with FitsImage(args.fits) as image:
        if image.shape != tuple(manifest["image_shape"]):
            raise ValueError("Source image shape mismatch")
        selected = plan(source, cfg, image.beam_fwhm_px)
        metadata = image.metadata()
    if args.limit:
        selected = selected[: args.limit]
    project = Path(__file__).parents[1]
    files = sorted(
        list((project / "filters").glob("*.py"))
        + list((project / "pipeline").glob("*.py"))
        + list((project / "imaging").glob("*.py"))
        + list((project / "settings").glob("*.py"))
    )
    input_stat = args.fits.stat()
    input_identity = json.dumps(
        dict(
            path=str(args.fits.resolve()),
            size=input_stat.st_size,
            mtime_ns=input_stat.st_mtime_ns,
        ),
        sort_keys=True,
    ).encode()
    signature = hashlib.sha256(
        b"".join(f.read_bytes() for f in files)
        + json.dumps(cfg, sort_keys=True).encode()
        + (source / "manifest.json").read_bytes()
        + input_identity
    ).hexdigest()
    print("eligible candidates", len(selected), flush=True)
    write_csv(out / "recovery_eligibility.csv", selected)
    with sqlite3.connect(out / "recovery_validation.sqlite", timeout=60) as state:
        state.execute("PRAGMA journal_mode=WAL")
        state.execute("PRAGMA busy_timeout=60000")
        state.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)"
        )
        state.execute(
            "CREATE TABLE IF NOT EXISTS validations (rank INTEGER PRIMARY KEY,tile_id INTEGER,local_index INTEGER,payload TEXT,error TEXT)"
        )
        saved = state.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if saved and saved[0] != signature:
            raise ValueError("Recovery source/code/config changed; use new output")
        state.execute(
            "INSERT OR REPLACE INTO meta VALUES ('signature',?)", (signature,)
        )
        state.commit()
        done = {r for r, in state.execute("SELECT rank FROM validations")}
        by_tile = defaultdict(set)
        for r in selected:
            if r["rank"] not in done:
                by_tile[r["tile_id"]].add((r["rank"], r["local_candidate_index"]))
        tasks = []
        with sqlite3.connect(
            f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
        ) as db:
            for tile_id, items in sorted(by_tile.items()):
                tile = json.loads(
                    db.execute(
                        "SELECT payload FROM tiles WHERE id=?", (tile_id,)
                    ).fetchone()[0]
                )
                tasks.append(
                    (
                        tile_id,
                        tile["core_start"],
                        [
                            (rank, index, tile["candidates"][index])
                            for rank, index in sorted(items)
                        ],
                    )
                )
        print("pending tiles", len(tasks), "resumed validations", len(done), flush=True)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
            initargs=(str(args.fits), cfg, str(source / "firstcheck/candidates.csv")),
        ) as pool:
            iterator = iter(tasks)
            active = {}
            for task in list(tasks[: 2 * args.workers]):
                next(iterator)
                active[pool.submit(validate_tile, task)] = task[0]
            count = len(done)
            while active:
                future = next(as_completed(active))
                active.pop(future)
                tile_id, result = future.result()
                for rank, index, payload, error in result:
                    state.execute(
                        "INSERT OR REPLACE INTO validations VALUES (?,?,?,?,?)",
                        (
                            rank,
                            tile_id,
                            index,
                            json.dumps(payload, allow_nan=False),
                            error,
                        ),
                    )
                state.commit()
                count += len(result)
                accepted = state.execute(
                    "SELECT COUNT(*) FROM validations WHERE payload LIKE '%\"recovery_validated\": true%' AND payload LIKE '%\"precision_validated\": true%'"
                ).fetchone()[0]
                if count % 10 < len(result) or not active:
                    print(
                        f"validated {count}/{len(selected)}; promoted {accepted}; elapsed {time.time()-started:.0f}s",
                        flush=True,
                    )
                dump_json(
                    out / "progress.json",
                    dict(
                        stage="original_pixel_recovery",
                        completed=count,
                        total=len(selected),
                        promoted=accepted,
                        elapsed_seconds=time.time() - started,
                    ),
                )
                task = next(iterator, None)
                if task is not None:
                    active[pool.submit(validate_tile, task)] = task[0]
        validation_rows = []
        changes = defaultdict(dict)
        for rank, tile_id, index, payload, error in state.execute(
            "SELECT * FROM validations ORDER BY rank"
        ):
            row = json.loads(payload)
            if row:
                public = {k: v for k, v in row.items() if not k.startswith("_")}
                public.update(
                    rank=rank,
                    tile_id=tile_id,
                    local_candidate_index=index,
                    error=error or "",
                )
                validation_rows.append(public)
                if row.get("recovery_validated") and row.get("precision_validated"):
                    changes[tile_id][index] = row
            elif error:
                validation_rows.append(dict(rank=rank, tile_id=tile_id, error=error))
        write_csv(out / "recovery_validations.csv", validation_rows)
    # Snapshot the full blind fit cache, replacing only positively validated fits.
    with (
        sqlite3.connect(
            f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
        ) as db,
        sqlite3.connect(out / "joint_state.sqlite") as target,
    ):
        db.backup(target)
        for tile_id, replacements in changes.items():
            tile = json.loads(
                target.execute(
                    "SELECT payload FROM tiles WHERE id=?", (tile_id,)
                ).fetchone()[0]
            )
            for index, row in replacements.items():
                tile["candidates"][index] = row
            target.execute(
                "UPDATE tiles SET payload=? WHERE id=?",
                (json.dumps(tile, allow_nan=False), tile_id),
            )
        target.commit()
        with FitsImage(args.fits) as image:
            report = export(target, image, out, cfg, False)
    for name in ("candidates.csv", "scan_manifest.json"):
        (out / "firstcheck").mkdir(exist_ok=True)
        shutil.copy2(source / "firstcheck" / name, out / "firstcheck" / name)
    dump_json(
        out / "configuration.json",
        dict(joint=cfg, recovery="original_pixel_spatial_holdout", signature=signature),
    )
    dump_json(
        out / "manifest.json",
        metadata
        | dict(
            method="observed_wall_joint_v6_original_pixel_recovery",
            source_run=str(source),
            source_signature=manifest["signature"],
            signature=signature,
            config=cfg,
            reused_blind_firstcheck=True,
            reference_positions_used=False,
            scope="limited_diagnostic" if args.limit else "full_cached_candidates",
            status="complete",
            recovery_attempts=len(validation_rows),
            recovery_positive_fits=sum(map(len, changes.values())),
            elapsed_seconds=time.time() - started,
        )
        | report,
    )
    print("EXPORT", json.dumps(report), flush=True)
    if not args.no_figures:
        # Reuse only figures for unchanged fits; newly validated fits are rendered anew.
        changed = {
            r["rank"]
            for r in validation_rows
            if r.get("recovery_validated") and r.get("precision_validated")
        }
        for tier in ("result", "unconfirmed_result"):
            for row in read_csv(out / tier / "catalog.csv"):
                if int(row["rank"]) in changed:
                    continue
                for oldtier in ("result", "unconfirmed_result"):
                    for suffix in ("", "_directions"):
                        old = source / oldtier / f"rank_{row['rank']}{suffix}.png"
                        if old.exists():
                            shutil.copy2(old, out / tier / old.name)
        with (
            sqlite3.connect(out / "joint_state.sqlite") as db,
            FitsImage(args.fits) as image,
        ):
            export(db, image, out, cfg, True)
        print("FIGURES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
