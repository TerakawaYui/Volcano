# Diagnostic & Presentation Figures Notebook

`Volcano_V6_Oral_Figures.ipynb` illustrates each stage of the `Volcano V6` detection and morphological validation pipeline on real survey cutouts or synthetic FITS data.

## Configuration

Edit the parameters in the first code cell before running top-to-bottom:

- `FITS_PATH`: Input FITS file (defaults to `G:/FitsArchive/G_Mosaic/G002.5+0.0IFx_Mosaic.fits`; falls back to a synthetic demonstration FITS if unavailable).
- `REAL_ROI`: Pixel cutout `(x0, y0, x1, y1)` for real-image inspection (defaults to the central `512 x 512` region).
- `BEAM_ARCSEC`: Explicit synthesized beam FWHM in arcseconds, required only if the FITS header omits beam keywords.
- `RUN_COMPARISONS`: Set to `True` to run the four-fold spatial holdout comparisons against disk and Gaussian-lobe models.

## Generated Figure Groups

Figures and metadata are exported to `outputs/oral_report/` (both PNG and vector PDF):

| Pipeline Stage | File Prefix |
| :--- | :--- |
| FITS header inspection and data axes | `01`, `02` |
| MeerKAT / SMGPS continuum plane overview | `03`, `04` |
| Synthetic input, tiling geometry, and beam scaling | `05`, `06` |
| Intensity normalization, multi-thresholding, and hole filling | `07`–`09` |
| Region filtering and envelope deduplication | `10`, `11` |
| Local background estimation, ring seeds, and fitting bounds | `12`–`14` |
| Joint background + PSF + shell optimization | `15`, `16` |
| Transverse wall profiles and azimuthal support metrics | `17`, `18` |
| Spatial checkerboard holdout and non-ring model competition | `19`, `20` |
| End-to-end automated detection summary | `21`–`24` |

## Notes on SMGPS Data Cubes

For SARAO MeerKAT Galactic Plane Survey (`SMGPS`, Goedhart et al. 2024, MNRAS, 531, 649) `I_Mosaic` and `IFx_Mosaic` cubes, the first plane (`SPECLNMF` index 0) stores the wideband fitted continuum intensity at the reference frequency (~1.36 GHz), which differs from the separately distributed zeroth-moment (`M0`) maps.

## Rebuilding the Notebook

- `build_oral_notebook.py` regenerates a clean unexecuted `Volcano_V6_Oral_Figures.ipynb` using only the Python standard library.
- `Volcano_V6_Oral_Figures.executed.ipynb` retains rendered cell outputs for quick offline viewing.
