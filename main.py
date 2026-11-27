"""Command-line interface for radio ring and shell detection in FITS images."""

import argparse
from pathlib import Path

from settings import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fits",
        type=Path,
        help="Input FITS file or survey directory (reads the first 2D spatial plane)",
    )
    parser.add_argument("--output", type=Path, help="Output run directory")
    parser.add_argument("--config", type=Path, help="JSON configuration override")
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker count")
    parser.add_argument(
        "--beam-arcsec",
        type=float,
        help="Synthesized beam FWHM in arcsec when absent from the FITS header",
    )
    parser.add_argument(
        "--beam-map",
        type=Path,
        help="JSON mapping of survey filenames to verified beam FWHM values",
    )
    parser.add_argument(
        "--max-radius-arcsec",
        type=float,
        help="Explicit upper sky-radius target in arcsec",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip diagnostic PNG figure rendering",
    )
    parser.add_argument(
        "--firstcheck",
        type=Path,
        help="Reuse an existing FirstCheck envelope directory and refit downstream stages",
    )
    parser.add_argument(
        "--recheck",
        type=Path,
        help="Re-evaluate cached candidate fits under current wall and holdout criteria",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be a positive integer")

    source = args.fits.resolve(strict=True)
    output = (
        args.output or Path(__file__).resolve().parent / "outputs" / source.stem
    ).resolve()

    if args.recheck:
        if (
            source.is_dir()
            or args.firstcheck
            or args.config
            or args.beam_arcsec
            or args.beam_map
        ):
            parser.error(
                "--recheck accepts a single FITS file and inherits the source run configuration"
            )
        from pipeline.precision import main as run_recheck

        command = [
            str(args.recheck),
            "--fits",
            str(source),
            "--output",
            str(output),
            "--workers",
            str(args.workers),
        ]
        if args.no_figures:
            command.append("--no-figures")
        run_recheck(command)
        return

    config = load_config(args.config)

    if source.is_dir():
        if args.firstcheck:
            parser.error("--firstcheck requires a single FITS image")
        if args.beam_arcsec:
            parser.error("Use --beam-map when running on a FITS directory")

        from pipeline.batch import run_archive

        reports = run_archive(
            source,
            output,
            config,
            args.workers,
            args.beam_map,
            not args.no_figures,
            max_radius_arcsec=args.max_radius_arcsec,
        )
        failed = any(r["status"] != "complete" for r in reports)
    else:
        beam_arcsec = args.beam_arcsec
        if beam_arcsec is None:
            from pipeline.batch import resolve_beam_override

            override = resolve_beam_override(source, overrides=args.beam_map)
            if override:
                beam_arcsec = float(override["beam_arcsec"])

        from pipeline.joint_search import run_image

        report = run_image(
            source,
            output,
            config,
            args.workers,
            beam_arcsec,
            not args.no_figures,
            firstcheck=args.firstcheck,
            max_radius_arcsec=args.max_radius_arcsec,
        )
        print(report, flush=True)
        failed = report["status"] != "complete"

    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
