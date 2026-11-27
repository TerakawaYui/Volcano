"""Batch projected 3D shell fitting for compact (`0.5-2 beam`) candidates."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback

from threadpoolctl import threadpool_limits

from filters.compact import VERSION, eligible, fit_compact
from filters.joint_model import background_maps, spectrum_from_background
from filters.proposals import EnvelopeIndex
from imaging.fits_image import FitsImage
from pipeline.joint_search import export, read_window
from pipeline.storage import dump_json, read_csv, serializable, write_csv

_image = None
_cfg = None
_env = None


def init(fits, cfg, envelopes):
    global _image, _cfg, _env
    threadpool_limits(1)
    _image = FitsImage(fits)
    _cfg = cfg
    _env = EnvelopeIndex(read_csv(envelopes))


def worker(task):
    tid, core, items = task
    raw, origin = read_window(_image, *core, _cfg)
    b, s, z, emission, good = background_maps(raw, _image.beam_fwhm_px, _cfg)
    power = spectrum_from_background(z, good, _image.beam_fwhm_px)
    out = []
    for rank, index, old in items:
        try:
            row = fit_compact(
                raw, b, s, emission, old, _image.beam_fwhm_px, power, _cfg, _env, origin
            )
            out.append((rank, index, serializable(row), None))
        except Exception as exc:
            out.append((rank, index, None, repr(exc) + traceback.format_exc(limit=4)))
    return tid, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--limit",
        type=int,
        help="Diagnostic subset only; not a complete catalogue experiment",
    )
    a = p.parse_args()
    source = a.source.resolve()
    out = a.output.resolve()
    if source == out or source in out.parents:
        raise ValueError("Use a separate output outside the immutable source run")
    if a.workers < 1:
        raise ValueError("workers must be positive")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest["status"] != "complete":
        raise ValueError("Source run must have completed")
    cfg = manifest["config"]
    root = Path(__file__).parents[1]
    with FitsImage(a.fits) as im:
        if list(im.shape) != manifest["image_shape"]:
            raise ValueError("Source image shape mismatch")
        beam = im.beam_fwhm_px
        metadata = im.metadata()
    selected = [r for r in read_csv(source / "catalog.csv") if r["tier"] != "result"]
    selected = [
        r
        for r in selected
        if eligible(
            dict(
                tier=r["tier"],
                envelope_supported=r.get("envelope_supported") == "True",
                r=float(r["r"]),
                shell_snr=float(r["shell_snr"]),
            ),
            beam,
            cfg,
        )
    ]
    selected.sort(key=lambda r: int(r["rank"]))
    if a.limit:
        selected = selected[: a.limit]
    write_csv(out / "compact_eligibility.csv", selected)
    files = sorted(
        [
            f
            for folder in (
                "filters",
                "pipeline",
                "imaging",
                "settings",
                "visualization",
            )
            for f in (root / folder).glob("*.py")
        ]
    )
    code = {
        str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }
    stat = a.fits.stat()
    identity = dict(
        path=str(a.fits.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns
    )
    signature = hashlib.sha256(
        json.dumps(
            dict(
                code=code,
                config=cfg,
                input=identity,
                source=manifest["signature"],
                version=VERSION,
                eligibility_sha256=hashlib.sha256(
                    (out / "compact_eligibility.csv").read_bytes()
                ).hexdigest(),
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    dump_json(
        out / "compact_provenance.json",
        dict(
            signature=signature,
            source=str(source),
            source_signature=manifest["signature"],
            code_sha256=code,
            input_identity=identity,
            version=VERSION,
            reference_positions_used=False,
            manual_labels_used=False,
            selection="all source weak candidates with 0.5 <= apparent radius / beam <= 2 and existing weak SNR floor",
            decision="existing weak observed-wall floor; resolved inner boundary in all training folds; sphere gain >= existing 10%, disk/blob gain >= existing 2%, >=3 winning folds and <=1 beam geometry spread",
        ),
    )
    base = metadata | dict(
        method="observed_wall_joint_v6_compact_projected_shell",
        source_run=str(source),
        source_signature=manifest["signature"],
        signature=signature,
        config=cfg,
        compact_version=VERSION,
        reference_positions_used=False,
        manual_labels_used=False,
        scope=(
            "limited_diagnostic" if a.limit else "all_eligible_weak_compact_candidates"
        ),
        eligible_candidates=len(selected),
    )
    dump_json(out / "manifest.json", base | dict(status="compact_searching"))
    with closing(sqlite3.connect(out / "compact_state.sqlite", timeout=60)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=60000")
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS validations (rank INTEGER PRIMARY KEY,tile_id INTEGER,local_index INTEGER,payload TEXT,error TEXT)"
        )
        old = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if old and old[0] != signature:
            raise ValueError("Source/code/config changed; use a new compact output")
        db.execute("INSERT OR REPLACE INTO meta VALUES ('signature',?)", (signature,))
        db.commit()
        done = {r for r, in db.execute("SELECT rank FROM validations")}
        bytile = defaultdict(list)
        for r in selected:
            if int(r["rank"]) not in done:
                bytile[int(r["tile_id"])].append(
                    (int(r["rank"]), int(r["local_candidate_index"]))
                )
        tasks = []
        with closing(
            sqlite3.connect(
                f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
            )
        ) as src:
            for tid, indices in sorted(bytile.items()):
                tile = json.loads(
                    src.execute(
                        "SELECT payload FROM tiles WHERE id=?", (tid,)
                    ).fetchone()[0]
                )
                tasks.append(
                    (
                        tid,
                        tile["core_start"],
                        [
                            (rank, index, tile["candidates"][index])
                            for rank, index in indices
                        ],
                    )
                )
        print(
            "COMPACT eligible",
            len(selected),
            "pending tiles",
            len(tasks),
            "resumed",
            len(done),
            flush=True,
        )
        count = len(done)
        with ProcessPoolExecutor(
            max_workers=a.workers,
            initializer=init,
            initargs=(str(a.fits), cfg, str(source / "firstcheck/candidates.csv")),
        ) as pool:
            iterator = iter(tasks)
            active = {}
            for _ in range(min(2 * a.workers, len(tasks))):
                task = next(iterator)
                active[pool.submit(worker, task)] = task[0]
            while active:
                f = next(as_completed(active))
                active.pop(f)
                tid, results = f.result()
                for rank, index, row, error in results:
                    db.execute(
                        "INSERT OR REPLACE INTO validations VALUES (?,?,?,?,?)",
                        (rank, tid, index, json.dumps(row, allow_nan=False), error),
                    )
                db.commit()
                count += len(results)
                positive = db.execute(
                    "SELECT COUNT(*) FROM validations WHERE json_extract(payload,'$.compact_validated')=1"
                ).fetchone()[0]
                if count % 20 < len(results) or not active:
                    print(
                        "COMPACT validated",
                        count,
                        "/",
                        len(selected),
                        "positive fits",
                        positive,
                        "seconds",
                        round(time.time() - started),
                        flush=True,
                    )
                dump_json(
                    out / "progress.json",
                    dict(
                        stage="compact_projected_shell",
                        completed=count,
                        total=len(selected),
                        positive_fits=positive,
                        elapsed_seconds=time.time() - started,
                    ),
                )
                task = next(iterator, None)
                if task is not None:
                    active[pool.submit(worker, task)] = task[0]
        saved = db.execute(
            "SELECT rank,tile_id,local_index,payload,error FROM validations ORDER BY rank"
        ).fetchall()
    public = []
    changes = defaultdict(dict)
    errors = 0
    for rank, tid, index, payload, error in saved:
        row = json.loads(payload)
        errors += bool(error)
        public.append(
            dict(
                rank=rank,
                tile_id=tid,
                local_candidate_index=index,
                **(
                    {k: v for k, v in row.items() if not k.startswith("_")}
                    if row
                    else dict(
                        compact_validated=False, reason="no_resolved_compact_limb"
                    )
                ),
                error=error or "",
            )
        )
        if row and row.get("compact_validated"):
            changes[tid][index] = row
    write_csv(out / "compact_validations.csv", public)
    if errors:
        dump_json(
            out / "manifest.json", base | dict(status="failed", compact_errors=errors)
        )
        raise RuntimeError(
            f"{errors} compact fits failed; inspect errors before claiming completion"
        )
    # Verify module integrity prior to merging updated tile payloads
    for name, digest in code.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Code changed during compact experiment: " + name)
    with (
        closing(
            sqlite3.connect(
                f"file:{source.as_posix()}/joint_state.sqlite?mode=ro", uri=True
            )
        ) as src,
        closing(sqlite3.connect(out / "joint_state.sqlite")) as target,
    ):
        src.backup(target)
        for tid, replacements in changes.items():
            tile = json.loads(
                target.execute(
                    "SELECT payload FROM tiles WHERE id=?", (tid,)
                ).fetchone()[0]
            )
            for index, row in replacements.items():
                tile["candidates"][index] = row
            target.execute(
                "UPDATE tiles SET payload=? WHERE id=?",
                (json.dumps(tile, allow_nan=False), tid),
            )
        target.commit()
        with FitsImage(a.fits) as im:
            report = export(target, im, out, cfg, False)
    (out / "firstcheck").mkdir(exist_ok=True)
    for name in ("candidates.csv", "scan_manifest.json"):
        shutil.copy2(source / "firstcheck" / name, out / "firstcheck" / name)
    dump_json(
        out / "configuration.json",
        dict(joint=cfg, compact_version=VERSION, signature=signature),
    )
    dump_json(
        out / "manifest.json",
        base
        | report
        | dict(
            status="complete",
            compact_errors=0,
            compact_attempts=len(saved),
            compact_positive_fits=sum(map(len, changes.values())),
            elapsed_seconds=time.time() - started,
        ),
    )
    print("COMPACT COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
