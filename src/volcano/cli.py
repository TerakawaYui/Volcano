"""Cross-platform command-line interface for Volcano V7.

Subcommands:
  volcano run   <fits-or-dir>  Run ring detection on a FITS file or survey folder.
  volcano score <catalog.csv>  Re-evaluate an exported catalog with updated thresholds.
  volcano split-result <dir>   Refresh clarity groups in a primary result directory.
  volcano audit <fits-dir>     Inspect FITS headers, WCS scales, and beam keywords.
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

from volcano.config import load_config, resolve_beam_override
from volcano.io import find_fits_files, inspect_first_plane
from volcano.pipeline import run_archive, run_image
from volcano.scoring import rescore_catalog_rows
from volcano.storage import dump_json, read_csv, write_csv
from volcano.visual import split_result


def _set_single_thread_blas() -> None:
    """Prevent BLAS/OpenMP oversubscription across worker processes."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _cmd_run(args: argparse.Namespace) -> int:
    if args.workers < 1:
        raise SystemExit("--workers must be a positive integer")
    _set_single_thread_blas()

    source = args.fits.resolve(strict=True)
    output = (args.output or Path("outputs") / source.stem).resolve()
    config = load_config(args.config)

    if source.is_dir():
        if args.beam_arcsec is not None:
            raise SystemExit("Use --beam-map when running on a FITS directory")
        reports = run_archive(
            source,
            output,
            config=config,
            workers=args.workers,
            beam_map=args.beam_map,
            render=not args.no_figures,
            max_radius_arcsec=args.max_radius_arcsec,
        )
        return 2 if any(r["status"] != "complete" for r in reports) else 0

    beam_arcsec = args.beam_arcsec
    if beam_arcsec is None:
        override = resolve_beam_override(source, overrides=args.beam_map)
        if override:
            beam_arcsec = float(override["beam_arcsec"])

    report = run_image(
        source,
        output,
        config=config,
        workers=args.workers,
        beam_arcsec=beam_arcsec,
        render=not args.no_figures,
        max_radius_arcsec=args.max_radius_arcsec,
    )
    print(report, flush=True)
    return 0 if report["status"] == "complete" else 2


def _cmd_score(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rows = read_csv(args.catalog)
    rescored = rescore_catalog_rows(rows, config)
    write_csv(args.output, rescored)

    tiers = Counter(r["tier"] for r in rescored)
    qt = Counter(r["quality_tier"] for r in rescored if r["tier"] == "result")
    print(f"Rescored {len(rescored)} rows -> {args.output}")
    print(f"  tiers: {dict(tiers)}")
    print(f"  quality_tiers (result): {dict(qt)}")
    return 0


def _cmd_split_result(args: argparse.Namespace) -> int:
    counts = split_result(args.directory, load_config(args.config))
    print(f"{args.directory} -> {counts}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    files = find_fits_files(args.root)
    rows = []
    for i, path in enumerate(files, 1):
        rows.append(inspect_first_plane(path))
        if i % 20 == 0 or i == len(files):
            print(f"Header audit: {i}/{len(files)}", flush=True)
    write_csv(args.output, rows)
    summary = dict(
        files=len(rows),
        ok=sum(r["status"] == "ok" for r in rows),
        has_header_beam=sum(bool(r.get("has_header_beam")) for r in rows),
        missing_beam=sum(r.get("beam_status") == "missing_beam" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
    )
    dump_json(args.output.with_suffix(".json"), summary)
    print(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="volcano",
        description="Volcano V7: training-free Galactic radio ring detection pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Detect radio rings in a FITS file or folder")
    p_run.add_argument("fits", type=Path, help="Input FITS image or survey directory")
    p_run.add_argument("--output", type=Path, help="Output directory")
    p_run.add_argument("--config", type=Path, help="Optional JSON config override")
    p_run.add_argument("--workers", type=int, default=3, help="Parallel worker count")
    p_run.add_argument("--beam-arcsec", type=float, help="Beam FWHM override [arcsec]")
    p_run.add_argument("--beam-map", type=Path, help="JSON mapping filenames to beams")
    p_run.add_argument("--max-radius-arcsec", type=float, help="Max search radius [arcsec]")
    p_run.add_argument("--no-figures", action="store_true", help="Skip diagnostic PNGs")
    p_run.set_defaults(func=_cmd_run)

    p_score = sub.add_parser(
        "score", help="Re-evaluate an exported catalog.csv under updated scoring rules"
    )
    p_score.add_argument("catalog", type=Path, help="Input catalog.csv or measurements.csv")
    p_score.add_argument("--output", type=Path, required=True, help="Output CSV path")
    p_score.add_argument("--config", type=Path, help="Optional JSON scoring override")
    p_score.set_defaults(func=_cmd_score)

    split = sub.add_parser("split-result", help="Group a saved result/ by visual clarity")
    split.add_argument("directory", type=Path, help="V7 result directory containing catalog.csv")
    split.add_argument("--config", type=Path, help="Optional JSON threshold override")
    split.set_defaults(func=_cmd_split_result)

    p_audit = sub.add_parser("audit", help="Audit FITS headers and beam metadata")
    p_audit.add_argument("root", type=Path, help="Directory of FITS files")
    p_audit.add_argument("--output", type=Path, required=True, help="Output CSV report")
    p_audit.set_defaults(func=_cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
