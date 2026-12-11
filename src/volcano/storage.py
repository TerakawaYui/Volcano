"""JSON/CSV serialization, atomic writes, and SHA-256 checkpoint signatures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np


def serializable(value):
    """Convert NumPy scalars, arrays, and ``Path`` objects into JSON-safe primitives."""
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serializable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def dump_json(path: str | Path, value) -> bool:
    """Write ``value`` atomically to ``path`` with retry backoff for Windows locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        serializable(value), ensure_ascii=False, indent=2, allow_nan=False
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)

        for attempt in range(16):
            try:
                os.replace(temporary, path)
                return True
            except PermissionError:
                if attempt == 15:
                    if path.name != "progress.json":
                        raise
                    warnings.warn(
                        "progress.json is temporarily locked; skipping status refresh.",
                        RuntimeWarning,
                        stacklevel=1,
                    )
                    return False
                time.sleep(min(0.05 * 2**attempt, 0.5))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return False


def write_csv(path: str | Path, rows, columns: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def checkpoint_signature(
    fits_path: str | Path, config: dict, source_files: list[Path]
) -> str:
    """Compute a SHA-256 digest over FITS file stat, resolved config, and module code."""
    fits_path = Path(fits_path)
    stat = fits_path.stat()
    digest = hashlib.sha256()
    digest.update(
        f"{fits_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    )
    digest.update(json.dumps(serializable(config), sort_keys=True).encode())
    for path in sorted(map(Path, source_files)):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
