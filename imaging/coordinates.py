"""In-memory header normalization for legacy spectral velocity unit strings."""

from astropy.wcs import WCS


def celestial_wcs(header):
    """Extract the 2D celestial WCS, normalizing non-standard `m/S` or `M/S` units."""
    corrected = header.copy()
    repairs = []

    n_axes = max(int(header.get("WCSAXES", 2)), int(header.get("NAXIS", 2)))
    for axis in range(3, n_axes + 1):
        ctype = str(header.get(f"CTYPE{axis}", "")).upper()
        unit = str(header.get(f"CUNIT{axis}", "")).strip()
        if ctype.startswith(("VELO", "VRAD", "VOPT")) and unit in ("m/S", "M/S"):
            corrected[f"CUNIT{axis}"] = "m/s"
            repairs.append(f"CUNIT{axis}: {unit} -> m/s ({ctype})")

    return WCS(corrected).celestial, repairs
