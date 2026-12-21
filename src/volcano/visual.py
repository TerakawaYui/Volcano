"""Publish two views of the final result catalog. Never move the original figures."""

from __future__ import annotations

import filecmp
import shutil
from collections import Counter
from pathlib import Path

from volcano.scoring import VERSION
from volcano.storage import read_csv, write_csv

GROUPS = ("clear", "tentative")
FIELDS = ("visual_score", "visual_class", "visual_reason")


def export_groups(
    root: Path, rows: list[dict], columns: list[str], *, figures: bool
) -> dict[str, int]:
    """Keep the existing flat layout for atlas tools and publish browsable copies."""
    if any(r.get("tier") != "result" or r.get("visual_class") not in GROUPS
           or r.get("detection_passed") not in (True, "True") for r in rows):
        raise ValueError("Expected only graded V8 detections")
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
                    raise FileNotFoundError(src)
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


def split_result(root: Path) -> dict[str, int]:
    """Refresh the published groups without changing any decision."""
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
        if (raw.get("selection_version") != VERSION or raw.get("detection_passed") != "True"
                or raw.get("visual_class") not in GROUPS):
            raise ValueError(f"Invalid V8 detection for rank {rank}")
    return export_groups(root, rows, list(rows[0]), figures=True)
