"""Publish two views of the final result catalog. Never move the original figures."""

from __future__ import annotations

import filecmp
import shutil
from collections import Counter
from pathlib import Path

from volcano.scoring import _coerce_csv_row, evaluate_quality_tier, visual_grade
from volcano.storage import read_csv, write_csv

GROUPS = ("clear", "tentative")
FIELDS = ("visual_score", "visual_class", "visual_reason")


def export_groups(
    root: Path, rows: list[dict], columns: list[str], *, figures: bool
) -> dict[str, int]:
    """Keep the existing flat layout for atlas tools and publish browsable copies."""
    # Relabel saved pre-freeze catalog rows without modifying the parent table.
    rows = [
        row | {"visual_class": "tentative"}
        if row["visual_class"] == "low_confidence" else row
        for row in rows
    ]
    counts = Counter(row["visual_class"] for row in rows)
    columns = list(dict.fromkeys([*columns, *FIELDS]))
    for group in GROUPS:
        folder = root / group
        if folder.is_symlink() or (folder / "catalog.csv").is_symlink():
            raise ValueError(f"Unexpected symlink in {folder}")
        folder.mkdir(parents=True, exist_ok=True)

    if figures:
        for row in rows:
            rank = int(row["rank"])
            for suffix in (".png", "_directions.png"):
                src = root / f"rank_{rank}{suffix}"
                if not src.is_file():
                    continue
                for group in GROUPS:
                    dest = root / group / src.name
                    if dest.is_symlink():
                        raise ValueError(f"Unexpected symlink: {dest}")
                    if dest.exists() and not filecmp.cmp(src, dest, shallow=False):
                        raise FileExistsError(
                            f"Refusing to replace different figure: {dest}"
                        )
                    if group == row["visual_class"]:
                        if not dest.exists():
                            shutil.copy2(src, dest)
                    elif dest.exists():
                        # Reclassification: remove only a redundant, identical copy.
                        dest.unlink()
    for group in GROUPS:
        subset = [r for r in rows if r["visual_class"] == group]
        write_csv(root / group / "catalog.csv", subset, columns)
    return {group: counts[group] for group in GROUPS}


def split_result(root: Path, cfg: dict) -> dict[str, int]:
    """Re-evaluate clarity from saved profiles, preserving original catalog values."""
    catalog = root / "catalog.csv"
    rows = read_csv(catalog)
    if not rows:
        raise ValueError(f"No rows in {catalog}")
    ranks = set()
    for raw in rows:
        if raw.get("tier") != "result" or raw.get("final_tier", "result") != "result":
            raise ValueError(
                "Select a result/ directory with only confirmed detections"
            )
        rank = raw.get("rank", "")
        if not rank.isdecimal() or int(rank) in ranks:
            raise ValueError(f"Invalid or duplicate rank: {rank}")
        ranks.add(int(rank))
        if (
            not {"original_arc_fraction", "original_contrast_sigma", "arc_fraction"}
            <= raw.keys()
        ):
            raise ValueError(
                "Missing V7 morphology profiles. Re-measure the original FITS."
            )
        row = _coerce_csv_row(raw)
        quality, flags = evaluate_quality_tier(row, cfg)
        row.update(quality_tier=quality, quality_flags=",".join(flags))
        raw.update(visual_grade(row, cfg))
    return export_groups(root, rows, list(rows[0]), figures=True)
