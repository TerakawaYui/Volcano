"""Memory-mapped FITS reader, celestial WCS handling, and survey header audit.

Maps to Paper Section 2.1 (Data) and Equation 1 (geometric-mean beam scale).
"""

from __future__ import annotations

import math
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np


def celestial_wcs(header) -> tuple[WCS, list[str]]:
    """Extract the 2D celestial WCS, normalizing non-standard ``m/S`` or ``M/S`` units."""
    corrected = header.copy()
    repairs: list[str] = []

    n_axes = max(int(header.get("WCSAXES", 2)), int(header.get("NAXIS", 2)))
    for axis in range(3, n_axes + 1):
        ctype = str(header.get(f"CTYPE{axis}", "")).upper()
        unit = str(header.get(f"CUNIT{axis}", "")).strip()
        if ctype.startswith(("VELO", "VRAD", "VOPT")) and unit in ("m/S", "M/S"):
            corrected[f"CUNIT{axis}"] = "m/s"
            repairs.append(f"CUNIT{axis}: {unit} -> m/s ({ctype})")

    return WCS(corrected).celestial, repairs


class FitsImage:
    """Lazy, memory-mapped reader for the first 2D spatial plane of a FITS file."""

    def __init__(self, path: str | Path, beam_arcsec: float | None = None):
        self.path = Path(path).resolve(strict=True)
        self.hdul = fits.open(
            self.path,
            memmap=True,
            lazy_load_hdus=True,
            do_not_scale_image_data=True,
            uint=False,
        )
        try:
            self.hdu_index = next(
                i
                for i, h in enumerate(self.hdul)
                if h.is_image
                and int(h.header.get("NAXIS", 0)) >= 2
                and h.header.get("NAXIS1", 0) > 1
                and h.header.get("NAXIS2", 0) > 1
            )
            self.hdu = self.hdul[self.hdu_index]
            self.header = self.hdu.header.copy()
            self.shape = (int(self.header["NAXIS2"]), int(self.header["NAXIS1"]))
            self.plane = [0] * (int(self.header["NAXIS"]) - 2)
            self.bscale = float(self.header.get("BSCALE", 1))
            self.bzero = float(self.header.get("BZERO", 0))
            self.blank = self.header.get("BLANK")

            with warnings.catch_warnings(record=True) as found:
                warnings.simplefilter("always", FITSFixedWarning)
                self.wcs, self.wcs_repairs = celestial_wcs(self.header)
            self.wcs_warnings = [str(w.message) for w in found]

            scales = np.asarray(proj_plane_pixel_scales(self.wcs), float)
            if (
                len(scales) != 2
                or not np.all(np.isfinite(scales))
                or np.any(scales <= 0)
            ):
                raise ValueError("A valid 2D celestial WCS is required")
            self.pixel_scale_deg = float(np.sqrt(np.prod(scales)))
            self.pixel_axis_scales_deg = scales.tolist()

            major, minor = self.header.get("BMAJ"), self.header.get("BMIN")
            self.beam_source = "BMAJ/BMIN"
            if not (major and minor):
                major, minor = self.header.get("CLEANBMJ"), self.header.get("CLEANBMN")
                self.beam_source = "CLEANBMJ/CLEANBMN"
            if not (major and minor):
                if beam_arcsec is None:
                    raise ValueError(
                        "Synthesized beam missing from FITS header; pass --beam-arcsec or --beam-map"
                    )
                major = minor = float(beam_arcsec) / 3600.0
                self.beam_source = "explicit_arcsec_override"

            self.beam_major_deg = float(major)
            self.beam_minor_deg = float(minor)
            if min(self.beam_major_deg, self.beam_minor_deg) <= 0:
                raise ValueError("Synthesized beam axes must be positive")

            self.beam_fwhm_px = (
                math.sqrt(self.beam_major_deg * self.beam_minor_deg)
                / self.pixel_scale_deg
            )
            self.beam_arcsec = 3600.0 * math.sqrt(
                self.beam_major_deg * self.beam_minor_deg
            )
            self.beam_pa_deg = float(
                self.header.get("BPA", self.header.get("CLEANBPA", 0))
            )
            self.telescop = str(self.header.get("TELESCOP", "")).strip()
            self.instrume = str(self.header.get("INSTRUME", "")).strip()
            self.object_name = str(self.header.get("OBJECT", "")).strip()

            # Memory-map only the first 2D spatial plane rather than the full cube.
            self.data = None
            compressed = isinstance(
                self.hdu, fits.CompImageHDU
            ) or self.path.name.lower().endswith(".gz")
            if not compressed:
                dtypes = {
                    8: "u1",
                    16: ">i2",
                    32: ">i4",
                    64: ">i8",
                    -32: ">f4",
                    -64: ">f8",
                }
                dtype = np.dtype(dtypes[int(self.header["BITPIX"])])
                offset = int(self.hdu.fileinfo()["datLoc"])
                expected = offset + self.shape[0] * self.shape[1] * dtype.itemsize
                if self.path.stat().st_size < expected:
                    raise ValueError("First spatial plane is truncated on disk")
                self.data = np.memmap(
                    self.path, dtype=dtype, mode="r", offset=offset, shape=self.shape
                )
        except BaseException:
            self.hdul.close()
            raise

    def read(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Read ``[y0:y1, x0:x1]`` as ``float32`` with BLANK masked to ``NaN``."""
        if self.data is not None:
            stored = self.data[int(y0) : int(y1), int(x0) : int(x1)]
        else:
            stored = self.hdu.section[
                tuple(self.plane) + (slice(int(y0), int(y1)), slice(int(x0), int(x1)))
            ]

        invalid = ~np.isfinite(stored)
        if self.blank is not None and np.issubdtype(stored.dtype, np.integer):
            invalid = invalid | (stored == self.blank)

        values = np.asarray(stored, dtype=np.float64)
        if self.bscale != 1 or self.bzero != 0:
            values = values * self.bscale + self.bzero
        values = values.astype(np.float32)
        values[invalid] = np.nan
        return values

    def galactic(self, x, y):
        """Convert 0-based pixel coordinates ``(x, y)`` to Galactic ``(l, b)`` [deg]."""
        sky = self.wcs.pixel_to_world(x, y).galactic
        if np.ndim(x) == 0:
            return float(sky.l.deg), float(sky.b.deg)
        return np.asarray(sky.l.deg), np.asarray(sky.b.deg)

    def metadata(self) -> dict:
        center_l, center_b = self.galactic(self.shape[1] / 2, self.shape[0] / 2)
        return dict(
            source_fits=str(self.path),
            image_shape=list(self.shape),
            hdu_index=self.hdu_index,
            nonspatial_indices=self.plane,
            pixel_scale_arcsec=3600.0 * self.pixel_scale_deg,
            beam_fwhm_px=self.beam_fwhm_px,
            beam_arcsec=self.beam_arcsec,
            beam_source=self.beam_source,
            beam_major_arcsec=3600.0 * self.beam_major_deg,
            beam_minor_arcsec=3600.0 * self.beam_minor_deg,
            beam_pa_deg=self.beam_pa_deg,
            telescop=self.telescop,
            instrume=self.instrume,
            object=self.object_name,
            center_gal_lon_deg=center_l,
            center_gal_lat_deg=center_b,
            bunit=str(self.header.get("BUNIT", "unspecified")),
            bscale=self.bscale,
            bzero=self.bzero,
            blank=self.blank,
            wcs_warnings=self.wcs_warnings,
            wcs_repairs=self.wcs_repairs,
        )

    def close(self) -> None:
        mapping = self.data
        self.data = None
        if mapping is not None:
            mapping._mmap.close()
        if self.hdu is not None and self.hdu._data_loaded:
            del self.hdu.data
        self.hdul.close()
        self.hdu = None

    def __enter__(self) -> FitsImage:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def normalize_tile(
    image: np.ndarray, low: float = 1.0, high: float = 99.5
) -> np.ndarray | None:
    """Clip and rescale finite tile intensities into ``[0, 1]`` using robust percentiles."""
    finite = np.isfinite(image)
    if finite.mean() < 0.8:
        return None
    values = image[finite]
    lo, hi = np.percentile(values, [low, high])
    if hi <= lo:
        return None
    return np.clip(
        (np.where(finite, image, np.median(values)) - lo) / (hi - lo), 0.0, 1.0
    ).astype(np.float32)


def find_fits_files(root: str | Path) -> list[Path]:
    """Return sorted paths to all FITS images under ``root``."""
    root = Path(root)
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.name.lower().endswith((".fits", ".fit", ".fts", ".fits.gz"))
    )


def inspect_first_plane(path: str | Path) -> dict:
    """Audit header WCS, beam keywords, and sample cutout validity for a FITS file."""
    result: dict = dict(source_fits=str(Path(path).resolve()), status="error")
    try:
        with fits.open(
            path, memmap=True, do_not_scale_image_data=True, uint=False
        ) as hdul:
            index = next(
                i
                for i, h in enumerate(hdul)
                if h.is_image
                and h.header.get("NAXIS", 0) >= 2
                and h.header.get("NAXIS1", 0) > 1
                and h.header.get("NAXIS2", 0) > 1
            )
            hdu = hdul[index]
            h = hdu.header
            shape = (int(h["NAXIS2"]), int(h["NAXIS1"]))
            plane = [0] * (int(h["NAXIS"]) - 2)

            file_size = Path(path).stat().st_size
            data_offset = hdu.fileinfo()["datLoc"]
            plane_bytes = shape[0] * shape[1] * abs(int(h["BITPIX"])) // 8

            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                wcs, repairs = celestial_wcs(h)
                scales = proj_plane_pixel_scales(wcs)
                world = wcs.pixel_to_world(shape[1] / 2, shape[0] / 2).galactic

            major, minor = h.get("BMAJ"), h.get("BMIN")
            source = "BMAJ/BMIN"
            if not (major and minor):
                major, minor = h.get("CLEANBMJ"), h.get("CLEANBMN")
                source = "CLEANBMJ/CLEANBMN"
            beam = (
                3600.0 * float(np.sqrt(float(major) * float(minor)))
                if major and minor
                else None
            )

            result.update(
                status="ok",
                has_header_beam=beam is not None,
                beam_status=source if beam is not None else "missing_beam",
                beam_arcsec=beam,
                hdu_index=index,
                width=shape[1],
                height=shape[0],
                file_size=file_size,
                first_plane_complete=file_size >= data_offset + plane_bytes,
                bunit=str(h.get("BUNIT", "unspecified")),
                pixel_scale_arcsec=float(np.sqrt(np.prod(scales))) * 3600.0,
                center_gal_lon_deg=float(world.l.deg),
                center_gal_lat_deg=float(world.b.deg),
                wcs_repairs=";".join(repairs),
                warnings=";".join(str(m.message) for m in messages),
            )
    except Exception as exc:
        result["error"] = repr(exc)
    return result
