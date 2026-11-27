"""Multi-FITS survey directory execution and beam-override lookup."""

import json
from pathlib import Path

from imaging.metadata import fits_files
from pipeline.joint_search import run_image
from pipeline.storage import dump_json, write_csv

DEFAULT_BEAM_MAP = (
    Path(__file__).resolve().parents[1] / "settings" / "archive_beams.json"
)


def resolve_beam_override(source, overrides=None, root=None):
    """Match `source` against `archive_beams.json` by relative path, filename, or suffix."""
    source = Path(source).resolve(strict=True)
    if overrides is None:
        overrides = (
            json.loads(DEFAULT_BEAM_MAP.read_text(encoding="utf-8"))
            if DEFAULT_BEAM_MAP.exists()
            else {}
        )
    elif isinstance(overrides, (str, Path)):
        overrides = json.loads(Path(overrides).read_text(encoding="utf-8"))

    override = None
    if root is not None:
        try:
            relative = source.relative_to(Path(root).resolve(strict=True))
            override = overrides.get(str(relative))
        except ValueError:
            override = None

    if override is None:
        override = overrides.get(source.name)

    if override is None:
        source_path = source.as_posix().casefold()
        matching_keys = [
            key
            for key in overrides
            if source_path.endswith("/" + key.replace("\\", "/").casefold())
        ]
        if matching_keys:
            override = overrides[max(matching_keys, key=len)]

    if override and (not override.get("source") or not override.get("beam_arcsec")):
        raise ValueError(
            f"Beam override entry must define both beam_arcsec and source: {source}"
        )
    return override


def run_archive(
    root, output, config, workers=3, beam_map=None, render=True, max_radius_arcsec=None
):
    """Run the detection pipeline sequentially across every FITS file under `root`."""
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve()
    overrides = (
        json.loads(Path(beam_map).read_text(encoding="utf-8"))
        if beam_map
        else (
            json.loads(DEFAULT_BEAM_MAP.read_text(encoding="utf-8"))
            if DEFAULT_BEAM_MAP.exists()
            else {}
        )
    )

    files = fits_files(root)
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
                config,
                workers,
                beam,
                render,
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
