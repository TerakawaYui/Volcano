"""Publish browsable model-preference views (preferred / contested) of result/."""

from __future__ import annotations

import filecmp
import shutil
from collections import Counter
from pathlib import Path

from volcano.storage import write_csv

GROUPS = ("preferred", "contested")
FIELDS = ("cv_status", "cv_preferred")


def export_groups(
    root: Path, rows: list[dict], columns: list[str], *, figures: bool
) -> dict[str, int]:
    """Keep flat layout in result/ and mirror copies into preferred/ and contested/."""
    if any(
        r.get("tier") != "result"
        or r.get("cv_status") not in GROUPS
        or r.get("detection_passed") not in (True, "True")
        for r in rows
    ):
        raise ValueError("Expected only accepted result detections")
    counts = Counter(row["cv_status"] for row in rows)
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
                    if group == row["cv_status"]:
                        if not dest.exists():
                            shutil.copy2(src, dest)
                    elif dest.exists():
                        dest.unlink()
    for group in GROUPS:
        subset = [r for r in rows if r["cv_status"] == group]
        write_csv(root / group / "catalog.csv", subset, columns)
    return {group: counts[group] for group in GROUPS}
