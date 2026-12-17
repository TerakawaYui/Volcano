"""End-to-end single-FITS and multi-FITS survey execution with SQLite checkpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sqlite3
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

from volcano.config import (
    DEFAULT_BEAM_MAP_PATH,
    load_config,
    resolve_beam_override,
    resolve_for_image,
)
from volcano.detector import detect_window
from volcano.io import FitsImage, find_fits_files
from volcano.scoring import grade_candidate, visual_grade
from volcano.visual import FIELDS as VISUAL_FIELDS, export_groups
from volcano.seeding import (
    EnvelopeCandidate,
    EnvelopeIndex,
    deduplicate_envelopes,
    scan_envelope_tile,
    tile_starts,
)
from volcano.storage import (
    checkpoint_signature,
    dump_json,
    read_csv,
    serializable,
    write_csv,
)

SRC_DIR = Path(__file__).resolve().parent
_CORE_FILES = [
    SRC_DIR / name
    for name in (
        "config.py",
        "io.py",
        "templates.py",
        "background.py",
        "seeding.py",
        "modeling.py",
        "validation.py",
        "scoring.py",
        "detector.py",
        "storage.py",
        "pipeline.py",
    )
]

# Worker-process globals (initialized once per spawned worker)
_worker_image: FitsImage | None = None
_worker_cfg: dict | None = None
_worker_envelopes: EnvelopeIndex | None = None


# ---------------------------------------------------------------------------
# Stage 1A: Full-image multi-threshold envelope scan (with SQLite resume)
# ---------------------------------------------------------------------------
def _init_envelope_worker(path: str, beam_arcsec: float | None) -> None:
    global _worker_image
    threadpool_limits(limits=1)
    _worker_image = FitsImage(path, beam_arcsec)


def _scan_envelope_batch(batch: list[tuple[int, int, int]], env_cfg: dict):
    found = []
    for _, x, y in batch:
        raw = _worker_image.read(
            x,
            y,
            min(x + env_cfg["tile_size"], _worker_image.shape[1]),
            min(y + env_cfg["tile_size"], _worker_image.shape[0]),
        )
        local = deduplicate_envelopes(scan_envelope_tile(raw, x, y, env_cfg), env_cfg)
        found.extend(c.row() for c in local)
    return [item[0] for item in batch], found


def scan_envelopes(
    fits_path: str | Path,
    output: str | Path,
    resolved_cfg: dict,
    metadata: dict,
    workers: int = 3,
    beam_arcsec: float | None = None,
    regions: list[tuple[int, int, int, int]] | None = None,
) -> Path:
    """Scan ``fits_path`` for coherent emission envelopes and write ``candidates.csv``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    env_cfg = resolved_cfg["envelopes"]
    shape = metadata["image_shape"]

    windows = [
        (i, x, y)
        for i, (x, y) in enumerate(
            (x, y)
            for y in tile_starts(shape[0], env_cfg["tile_size"], env_cfg["overlap"])
            for x in tile_starts(shape[1], env_cfg["tile_size"], env_cfg["overlap"])
        )
    ]
    if regions is not None:
        windows = [
            (i, x, y)
            for i, x, y in windows
            if any(
                x < x1
                and y < y1
                and x + env_cfg["tile_size"] > x0
                and y + env_cfg["tile_size"] > y0
                for x0, y0, x1, y1 in regions
            )
        ]

    sig = checkpoint_signature(
        fits_path,
        dict(envelopes=env_cfg, beam_arcsec=beam_arcsec, regions=regions, metadata=metadata),
        [SRC_DIR / "seeding.py", SRC_DIR / "io.py", SRC_DIR / "pipeline.py"],
    )

    with closing(sqlite3.connect(output / "scan_state.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS tiles (id INTEGER PRIMARY KEY, payload TEXT)")
        saved = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if saved and saved[0] != sig:
            raise ValueError(
                "Envelope scan inputs or config differ from checkpoint; use a new output directory"
            )
        db.execute("INSERT OR REPLACE INTO meta VALUES ('signature', ?)", (sig,))
        db.commit()

        complete = {i for (i,) in db.execute("SELECT id FROM tiles")}
        pending = [w for w in windows if w[0] not in complete]
        started = time.time()

        def write_manifest(status: str, extra: dict | None = None) -> None:
            payload = metadata | dict(
                status=status,
                signature=sig,
                config=env_cfg,
                tiles_available=len(windows),
                tiles_completed=len(complete),
                elapsed_seconds=round(time.time() - started, 1),
            )
            if extra:
                payload.update(extra)
            dump_json(output / "scan_manifest.json", payload)

        write_manifest("scanning")
        if pending:
            batch_size = 32
            batches = [
                pending[i : i + batch_size] for i in range(0, len(pending), batch_size)
            ]
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_envelope_worker,
                initargs=(str(fits_path), beam_arcsec),
            ) as pool:
                futures = [pool.submit(_scan_envelope_batch, b, env_cfg) for b in batches]
                for idx, future in enumerate(as_completed(futures), 1):
                    ids, found = future.result()
                    db.executemany(
                        "INSERT INTO tiles VALUES (?, ?)",
                        [
                            (i, json.dumps(found if j == 0 else [], allow_nan=True))
                            for j, i in enumerate(ids)
                        ],
                    )
                    db.commit()
                    complete.update(ids)
                    if idx % 8 == 0 or idx == len(batches):
                        print(
                            f"envelope tiles {len(complete)}/{len(windows)} "
                            f"({time.time() - started:.0f}s)",
                            flush=True,
                        )
                        write_manifest("scanning")

        found_all = []
        for _, payload in db.execute("SELECT id, payload FROM tiles ORDER BY id"):
            found_all.extend(EnvelopeCandidate(**row) for row in json.loads(payload))

    found_all.sort(
        key=lambda c: (
            -c.score,
            c.center_y,
            c.center_x,
            c.radius_px,
            c.threshold,
            c.scale,
        )
    )
    candidates = deduplicate_envelopes(found_all, env_cfg)

    rows = []
    with FitsImage(fits_path, beam_arcsec) as image:
        for rank, cand in enumerate(candidates, 1):
            cand.rank = rank
            cand.gal_lon_deg, cand.gal_lat_deg = image.galactic(
                cand.center_x, cand.center_y
            )
            cand.radius_arcmin = cand.radius_px * image.pixel_scale_deg * 60.0
            row = cand.row()
            identity = f"{cand.center_x:.5f}|{cand.center_y:.5f}|{cand.radius_px:.5f}"
            row["candidate_id"] = (
                "envelope-" + hashlib.sha256(identity.encode()).hexdigest()[:16]
            )
            rows.append(row)

    out_csv = output / "candidates.csv"
    write_csv(
        out_csv,
        rows,
        list(EnvelopeCandidate.__dataclass_fields__) + ["candidate_id"],
    )
    write_manifest("complete", dict(candidates=len(rows)))
    print(f"envelope scan complete: {len(rows)} candidates", flush=True)
    return out_csv


# ---------------------------------------------------------------------------
# Stages 1B–3: Windowed joint detection, deduplication, and export
# ---------------------------------------------------------------------------
def search_windows(shape: tuple[int, int], det_cfg: dict) -> list[tuple[int, int, int]]:
    """Generate ``(tile_id, x, y)`` search-core origins tiling ``shape``."""
    return [
        (i, x, y)
        for i, (x, y) in enumerate(
            (x, y)
            for y in range(0, shape[0], det_cfg["stride"])
            for x in range(0, shape[1], det_cfg["stride"])
        )
    ]


def read_context_window(
    image: FitsImage, x: int, y: int, det_cfg: dict
) -> tuple[np.ndarray, tuple[int, int]]:
    """Read a ``context_size x context_size`` cutout padded with ``NaN`` at edges."""
    size = det_cfg["context_size"]
    halo = (size - det_cfg["search_size"]) // 2
    x0, y0 = x - halo, y - halo
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(image.shape[1], x0 + size), min(image.shape[0], y0 + size)

    raw = np.full((size, size), np.nan, dtype=np.float32)
    raw[ya - y0 : yb - y0, xa - x0 : xb - x0] = image.read(xa, ya, xb, yb)
    return raw, (x0, y0)


def _init_search_worker(
    path: str, cfg: dict, beam_arcsec: float | None, envelope_path: str
) -> None:
    global _worker_image, _worker_cfg, _worker_envelopes
    threadpool_limits(1)
    _worker_image = FitsImage(path, beam_arcsec)
    _worker_cfg = cfg
    _worker_envelopes = EnvelopeIndex(read_csv(envelope_path))


def _process_window(
    image: FitsImage,
    window: tuple[int, int, int],
    cfg: dict,
    envelopes: EnvelopeIndex | None = None,
) -> dict:
    tile_id, x, y = window
    det_cfg = cfg["detection"]
    raw, origin = read_context_window(image, x, y, det_cfg)
    halo = (det_cfg["context_size"] - det_cfg["search_size"]) // 2
    core = raw[halo : halo + det_cfg["search_size"], halo : halo + det_cfg["search_size"]]

    if np.isfinite(core).sum() < 10:
        result = dict(status="no_coverage", candidates=[], proposals=[], proposal_n=0)
    else:
        result = detect_window(raw, image.beam_fwhm_px, cfg, envelopes, origin)

    result["candidates"] = [
        r
        for r in result["candidates"]
        if 0 <= r["x"] + origin[0] < image.shape[1]
        and 0 <= r["y"] + origin[1] < image.shape[0]
    ]
    result.update(tile_id=tile_id, core_start=[x, y], origin=list(origin))
    result.setdefault("status", "complete")
    return result


def _search_worker(window: tuple[int, int, int]) -> tuple[int, dict]:
    try:
        return window[0], serializable(
            _process_window(_worker_image, window, _worker_cfg, _worker_envelopes)
        )
    except Exception as exc:
        return window[0], dict(
            status="error",
            error=repr(exc),
            traceback=traceback.format_exc(limit=6),
            candidates=[],
            tile_id=window[0],
            core_start=list(window[1:]),
        )


def _tile_records(tile: dict, cfg: dict):
    max_refine = cfg["detection"]["max_refine"]
    for index, local in enumerate(tile.get("candidates", [])):
        row = {k: v for k, v in local.items() if not k.startswith("_")}
        row.update(grade_candidate(local, cfg))
        row.update(
            rank=tile["tile_id"] * max_refine + index + 1,
            candidate_id=f"ring-{tile['tile_id']:06d}-{index:02d}",
            tile_id=tile["tile_id"],
            local_candidate_index=index,
            fitted_center_x=local["x"] + tile["origin"][0],
            fitted_center_y=local["y"] + tile["origin"][1],
            fitted_radius_px=local["r"],
            evidence_score=local["shell_snr"],
        )
        yield row


def deduplicate_candidates(
    rows: list[dict], beam: float
) -> tuple[list[dict], dict[int, int]]:
    """Merge duplicate detections across overlapping windows via spatial hashing."""

    def priority(row: dict):
        gains = [row.get("precision_cv_disk_gain"), row.get("precision_cv_blob_gain")]
        margin = min(
            float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -1e30
            for v in gains
        )
        return (row["tier"] != "result", -margin, -row["shell_snr"], row["rank"])

    ordered = sorted(rows, key=priority)
    cell = max(beam, 1.0)
    buckets: dict[tuple[int, int], list[dict]] = defaultdict(list)
    kept: list[dict] = []
    duplicates: dict[int, int] = {}

    for row in ordered:
        x, y, r = row["fitted_center_x"], row["fitted_center_y"], row["r"]
        key = (math.floor(x / cell), math.floor(y / cell))
        match = None
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                for other in buckets[(key[0] + dx, key[1] + dy)]:
                    tolerance = min(0.45 * min(r, other["r"]), 1.5 * beam)
                    if (
                        0.70 <= r / other["r"] <= 1.40
                        and math.hypot(
                            x - other["fitted_center_x"], y - other["fitted_center_y"]
                        )
                        <= tolerance
                    ):
                        match = other
                        break
                if match is not None:
                    break
            if match is not None:
                break

        if match is None:
            kept.append(row)
            buckets[key].append(row)
        else:
            duplicates[row["rank"]] = match["rank"]

    return kept, duplicates


def export_catalog(
    db: sqlite3.Connection,
    image: FitsImage,
    output: Path,
    cfg: dict,
    render: bool = True,
) -> dict:
    """Export deduplicated catalogs, full measurement table, and diagnostic PNGs."""
    accepted = []
    counts: Counter = Counter()
    reasons: Counter = Counter()
    columns: set[str] = set()
    proposals = 0
    candidates = 0

    for (payload,) in db.execute("SELECT payload FROM tiles ORDER BY id"):
        tile = json.loads(payload)
        proposals += tile.get("proposal_n", 0)
        for row in _tile_records(tile, cfg):
            candidates += 1
            columns.update(row)
            counts[row["tier"]] += 1
            if row["tier"] == "excluded":
                reasons[row["reason"]] += 1
            else:
                accepted.append(row)

    kept, duplicates = deduplicate_candidates(accepted, image.beam_fwhm_px)
    if kept:
        lon, lat = image.galactic(
            np.array([r["fitted_center_x"] for r in kept]),
            np.array([r["fitted_center_y"] for r in kept]),
        )
        for row, l_deg, b_deg in zip(kept, lon, lat):
            row.update(
                fitted_gal_lon_deg=float(l_deg),
                fitted_gal_lat_deg=float(b_deg),
                fitted_radius_arcsec=row["r"] * image.pixel_scale_deg * 3600.0,
                beam_fwhm_px=float(image.beam_fwhm_px),
                radius_beams=float(row["r"] / image.beam_fwhm_px),
            )

    primary = [r for r in kept if r["tier"] == "result"]
    for row in primary:
        row.update(visual_grade(row, cfg))
    catalog_columns = (
        sorted(set().union(*(set(r) for r in kept)))
        if kept
        else ["rank", "candidate_id", "tier", "quality_tier", "morphology_score", "quality_flags"]
    )
    catalog_columns = list(dict.fromkeys([*catalog_columns, *VISUAL_FIELDS]))
    write_csv(output / "catalog.csv", kept, catalog_columns)
    for group in ("result", "unconfirmed_result"):
        write_csv(
            output / group / "catalog.csv",
            [r for r in kept if r["tier"] == group],
            catalog_columns,
        )

    with (output / "measurements.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            sorted(columns | {"duplicate_of_rank", "final_tier"}),
            extrasaction="ignore",
        )
        writer.writeheader()
        for (payload,) in db.execute("SELECT payload FROM tiles ORDER BY id"):
            for row in _tile_records(json.loads(payload), cfg):
                row.update(
                    duplicate_of_rank=duplicates.get(row["rank"], ""),
                    final_tier=(
                        "duplicate" if row["rank"] in duplicates else row["tier"]
                    ),
                )
                writer.writerow(row)

    if render and kept:
        from volcano.plots import save_diagnostic_figures

        by_tile: dict[int, list[dict]] = defaultdict(list)
        for row in kept:
            by_tile[row["tile_id"]].append(row)

        for tile_id, items in sorted(by_tile.items()):
            payload = db.execute(
                "SELECT payload FROM tiles WHERE id=?", (tile_id,)
            ).fetchone()[0]
            tile = json.loads(payload)
            raw, origin = read_context_window(
                image, *tile["core_start"], cfg["detection"]
            )
            for row in items:
                dest = output / row["tier"] / f"rank_{row['rank']}.png"
                dirs = output / row["tier"] / f"rank_{row['rank']}_directions.png"
                if dest.exists() and dirs.exists():
                    continue
                fit = tile["candidates"][row["local_candidate_index"]]
                save_diagnostic_figures(
                    dest, raw, fit, image.beam_fwhm_px, row, origin, cfg, image.wcs
                )

    visual_counts = export_groups(output / "result", primary, catalog_columns, figures=render)
    return dict(
        proposals=proposals,
        candidates=candidates,
        result=len(primary),
        visual_counts=visual_counts,
        morphology_counts=dict(Counter(str(r["morphology_score"]) for r in kept)),
        quality_tiers=dict(
            Counter(
                r.get("quality_tier", "unspecified")
                for r in kept
                if r["tier"] == "result"
            )
        ),
        unconfirmed_result=sum(r["tier"] == "unconfirmed_result" for r in kept),
        duplicates=len(duplicates),
        exclusion_reasons=dict(reasons),
        figures_written=render,
    )


def run_image(
    fits_path: str | Path,
    output: str | Path,
    config: dict | None = None,
    workers: int = 3,
    beam_arcsec: float | None = None,
    render: bool = True,
    max_radius_arcsec: float | None = None,
) -> dict:
    """Run the full Volcano V7 pipeline on a single FITS image."""
    config = config or load_config()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    if (output / "manifest.json").exists():
        previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if previous.get("method") != "volcano_v7":
            raise ValueError(
                "Output directory belongs to a different pipeline version; use a new path"
            )

    environment = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("numpy", "scipy", "astropy", "matplotlib")
    }

    with FitsImage(fits_path, beam_arcsec) as image:
        metadata = image.metadata()
        resolved = resolve_for_image(config, metadata, max_radius_arcsec)
        all_windows = search_windows(image.shape, resolved["detection"])

    envelope_path = scan_envelopes(
        fits_path,
        output / "envelopes",
        resolved,
        metadata,
        workers=workers,
        beam_arcsec=beam_arcsec,
    )

    sig = checkpoint_signature(
        fits_path,
        dict(config=resolved, environment=environment, metadata=metadata, beam_arcsec=beam_arcsec),
        _CORE_FILES,
    )

    state = output / "state.sqlite"
    started = time.time()
    with closing(sqlite3.connect(state)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS tiles (id INTEGER PRIMARY KEY, payload TEXT)")
        saved = db.execute("SELECT value FROM meta WHERE key='signature'").fetchone()
        if saved and saved[0] != sig:
            raise ValueError(
                "Input FITS, configuration, or source code changed; use a new output directory"
            )
        db.execute("INSERT OR REPLACE INTO meta VALUES ('signature', ?)", (sig,))
        db.commit()

        complete = {
            i
            for i, payload in db.execute("SELECT id, payload FROM tiles")
            if json.loads(payload)["status"] != "error"
        }
        pending = [w for w in all_windows if w[0] not in complete]

        base = metadata | dict(
            method="volcano_v7",
            signature=sig,
            config=resolved,
            environment=environment,
            tiles_total=len(all_windows),
        )
        dump_json(
            output / "manifest.json",
            base | dict(status="searching", tiles_completed=len(complete)),
        )
        dump_json(output / "configuration.json", dict(signature=sig, config=resolved))
        print(
            f"volcano search: {len(complete)} resumed, {len(pending)} pending / {len(all_windows)} tiles",
            flush=True,
        )

        if pending:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_search_worker,
                initargs=(str(fits_path), resolved, beam_arcsec, str(envelope_path)),
            ) as pool:
                iterator = iter(pending)
                active = {}
                for _ in range(min(len(pending), 2 * workers)):
                    w = next(iterator)
                    active[pool.submit(_search_worker, w)] = w[0]

                while active:
                    future = next(as_completed(active))
                    active.pop(future)
                    tile_id, payload = future.result()
                    db.execute(
                        "INSERT OR REPLACE INTO tiles VALUES (?, ?)",
                        (tile_id, json.dumps(payload, allow_nan=False)),
                    )
                    db.commit()
                    complete.add(tile_id)
                    elapsed = time.time() - started
                    print(
                        f"search tiles {len(complete)}/{len(all_windows)} "
                        f"[last={tile_id}: {payload['status']}, {elapsed:.0f}s]",
                        flush=True,
                    )
                    dump_json(
                        output / "progress.json",
                        dict(
                            stage="search",
                            completed=len(complete),
                            total=len(all_windows),
                            last_tile=tile_id,
                            last_status=payload["status"],
                            elapsed_seconds=elapsed,
                        ),
                    )
                    nxt = next(iterator, None)
                    if nxt is not None:
                        active[pool.submit(_search_worker, nxt)] = nxt[0]

        with FitsImage(fits_path, beam_arcsec) as image:
            report = export_catalog(db, image, output, resolved, render)

        statuses = Counter(
            json.loads(p)["status"] for (p,) in db.execute("SELECT payload FROM tiles")
        )
        report.update(
            status="complete_with_errors" if statuses["error"] else "complete",
            tiles_completed=len(all_windows),
            tile_statuses=dict(statuses),
            measurement_errors=statuses["error"],
        )
        dump_json(
            output / "manifest.json",
            base | report | dict(elapsed_seconds=time.time() - started),
        )
    return report


def run_archive(
    root: str | Path,
    output: str | Path,
    config: dict | None = None,
    workers: int = 3,
    beam_map: str | Path | None = None,
    render: bool = True,
    max_radius_arcsec: float | None = None,
) -> list[dict]:
    """Run Volcano V7 sequentially over every FITS image under ``root``."""
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve()
    config = config or load_config()
    overrides_path = Path(beam_map) if beam_map else DEFAULT_BEAM_MAP_PATH
    overrides = (
        json.loads(overrides_path.read_text(encoding="utf-8"))
        if overrides_path.exists()
        else {}
    )

    files = find_fits_files(root)
    if not files:
        raise ValueError(f"No FITS files found under {root}")

    reports = []
    for source in files:
        relative = source.relative_to(root)
        destination = output / relative.with_suffix("")
        override = resolve_beam_override(source, overrides=overrides, root=root)
        beam = float(override["beam_arcsec"]) if override else None

        try:
            report = run_image(
                source,
                destination,
                config=config,
                workers=workers,
                beam_arcsec=beam,
                render=render,
                max_radius_arcsec=max_radius_arcsec,
            )
            actual = json.loads(
                (destination / "manifest.json").read_text(encoding="utf-8")
            )
            report.update(
                status=actual["status"],
                source_fits=str(source),
                output=str(destination),
                beam_override_source=override.get("source") if override else "",
            )
        except Exception as exc:
            report = dict(
                status="failed",
                source_fits=str(source),
                output=str(destination),
                error=repr(exc),
            )

        reports.append(report)
        write_csv(output / "archive_status.csv", reports)
        dump_json(output / "archive_status.json", reports)
    return reports
