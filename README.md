# Volcano V6

Unsupervised detection and morphological validation of Galactic and Magellanic radio rings, shells, and partial arcs in continuum FITS images.

## Overview

`Volcano V6` identifies limb-brightened ring and arc structures directly from the first 2D spatial plane of astronomical FITS images or spectral cubes (such as MFS continuum planes), adapting its matched-filter bank and fitting bounds automatically to the WCS pixel scale and synthesized beam of each survey:

1. **Multi-threshold envelope scan (`firstcheck`)**: Extracts candidate bright emission envelopes across overlapping tiles using adaptive histogram thresholds and morphological hole-filling.
2. **Matched-filter seeding & joint fitting**: Convolves locally whitened backgrounds with an orthogonalized harmonic ring/arc filter bank, then jointly fits planar background gradients, unresolved point sources, and elliptical shell/arc profiles via non-negative least squares (`NNLS`) and bounded nonlinear least squares.
3. **Transverse wall profiling**: Samples original and point-source-subtracted intensity profiles along outward ellipse normals without crossing the geometric centre, quantifying azimuthal wall completeness, inner cavity drop, outer drop, and contiguous arc length in beam units.
4. **Spatial block cross-validation**: Evaluates four-fold spatial block holdout residuals against competing non-ring morphologies (filled elliptical disks, single elongated Gaussians, and double Gaussian lobes) sharing identical background and point-source terms.
5. **Single-pass quality grading**: Separates confirmed detections (`result`) from candidates requiring visual inspection (`unconfirmed_result`), and assigns dimensionless morphological quality tiers (`gold`, `silver`, `borderline`) in a single pass.

## Installation

Python 3.10+ is recommended. Create a virtual environment and install the scientific dependencies:

```powershell
git clone https://github.com/TerakawaYui/Volcano.git
cd Volcano
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Quick Start

### PowerShell wrapper

`run.ps1` sets single-threaded BLAS environment variables for worker pools, resolves verified beam overrides from `settings/archive_beams.json` when FITS headers omit `BMAJ`/`BMIN`, and logs console output to the run directory:

```powershell
# Single FITS mosaic or cube
.\run.ps1 -FitsPath "path\to\G002.5+0.0IFx_Mosaic.fits" -Workers 3

# Survey directory batch mode
.\run.ps1 -FitsPath "path\to\CGPS" -Workers 3

# Explicit sky-radius cap (arcsec) or custom Python interpreter
.\run.ps1 -FitsPath "path\to\GLOSTAR_D-I_358-60.fits" -Workers 3 -MaxRadiusArcsec 120
```

To resume an interrupted run, invoke the same command pointing `-OutputDir` to the existing run directory.

### Python CLI

```powershell
# Standard full-image search
python main.py INPUT.fits --output outputs/run_name --workers 3

# Reuse an existing FirstCheck envelope scan and refit downstream stages
python main.py INPUT.fits --firstcheck PREVIOUS_RUN/firstcheck --output outputs/refitted --workers 3

# Re-evaluate cached fits under current wall and cross-validation criteria
python main.py INPUT.fits --recheck PREVIOUS_RUN --output outputs/rechecked --workers 3
```

Optional supplemental workflows (`Refits`, `Full`, `Compact`) for compact projected 3D shells (`0.5 <= r/beam <= 2.0`) are provided via `Complete-Recall.ps1`:

```powershell
.\Complete-Recall.ps1 -SourceRun outputs\run_name -Fits INPUT.fits -Output outputs\compact_run -Mode Compact -Workers 6
```

## Survey Adaptation

- **Galactic Plane MeerKAT products** (e.g., SMGPS `1.5"/px`, `8"` beam; Galactic Centre `1.1"/px`, `4"` beam; `|b| <= 10 deg`): Seed radii automatically cover up to `60"` (`63.6"` upper fitting bound) for direct completeness comparison against 1-arcmin Galactic radio ring catalogues.
- **Other radio continuum surveys** (e.g., Magellanic MeerKAT `LMC`/`SMC`, `GLOSTAR`, `VLA C+D + GBT`, `CGPS`, `VGPS`): Seed and fitting radii scale proportionally with the synthesized beam FWHM in pixels (`beam_scaled`), reading `BMAJ`/`BMIN`, `CLEANBMJ`/`CLEANBMN`, or verified survey entries in `settings/archive_beams.json`.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `main.py`, `run.ps1` | Primary CLI and PowerShell entry points for single-FITS, archive, `--firstcheck`, and `--recheck` modes |
| `settings/` | Default pipeline configuration (`defaults.json`), parameter validation (`schema.py`), and survey beam metadata (`archive_beams.json`) |
| `imaging/` | Memory-mapped first-plane FITS reader, celestial WCS handling, and archive header auditing |
| `filters/` | Envelope extraction, harmonic matched filtering, joint shell/PSF fitting, transverse wall profiling, and spatial holdout validation |
| `pipeline/` | Multi-process tile scheduling, SQLite checkpointing, cross-tile deduplication, and optional compact/recovery workflows |
| `visualization/` | Diagnostic 4-panel Galactic WCS figures and sector-resolved radial profile plots |
| `checks/` | Synthetic positive/negative morphology regression suite (`synthetic_controls.py`) |
| `notebooks/` | Reproducible diagnostic figure generator (`Volcano_V6_Oral_Figures.ipynb`) |

## Outputs

Each run directory contains:

- `catalog.csv`: Deduplicated detections across `result` and `unconfirmed_result`, including Galactic coordinates `(l, b)`, fitted angular radii, dimensionless `radius_beams`, wall metrics, cross-validation gains, and `quality_tier` (`gold` / `silver` / `borderline`).
- `result/` & `unconfirmed_result/`: Tier-separated sub-catalogues and diagnostic PNG figures (`rank_*.png` and `rank_*_directions.png`).
- `measurements.csv`: Unfiltered per-tile candidate measurements and exclusion reasons.
- `manifest.json` & `configuration.json`: Resolved pipeline parameters, package versions, and execution provenance.
- `firstcheck/` & `joint_state.sqlite`: Envelope proposals and resumable tile-level checkpoints.
