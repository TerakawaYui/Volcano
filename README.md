# Volcano V7

Automated, training-free detection, forward modeling, and quality grading of Galactic radio rings, shells, and partial arcs in continuum FITS images.

## Architecture & Paper Method Mapping

`Volcano V7` is structured as a strict, acyclic Python package (`src/volcano/`) in which each module maps directly to a stage of the method described in the accompanying manuscript:

| Pipeline Stage | Module | Role |
| :--- | :--- | :--- |
| Data & Beam Scale (Eq. 1) | `src/volcano/io.py`, `config.py` | Memory-mapped first-plane FITS reader, celestial WCS handling, and beam-normalized radius scaling |
| Background & 2D PSD (Eq. 2) | `src/volcano/background.py` | Two-pass masked mesh background $B(x,y)$, robust noise $s(x,y)$, and empirical 2D noise PSD $P(\mathbf{k})$ |
| Analytical Templates (Eq. 5) | `src/volcano/templates.py` | Beam-convolved elliptical ring, arc, $m=1$ modulated ring, and filled-disk templates |
| Stage 1: Seeding (Eq. 3) | `src/volcano/seeding.py` | Multi-threshold emission envelopes and orthogonalized harmonic ($m=0,1,2$) FFT matched filtering |
| Stage 2: Joint Modeling (Eq. 4) | `src/volcano/modeling.py` | Local planar background, embedded PSF sources, and shell fitting via NNLS + bounded NLS |
| Stage 3: Validation (Eq. 6) | `src/volcano/validation.py` | Center-safe outward radial wall profiling (before/after PSF removal) and 4-fold spatial-block CV |
| Quality Grading (Sec. 2.3) | `src/volcano/scoring.py` | Unified acceptance gates, dimensionless `gold`/`silver`/`borderline` grading, and catalog re-scoring |
| Orchestration & I/O | `src/volcano/detector.py`, `pipeline.py`, `plots.py`, `cli.py` | Single-window linear orchestrator, multi-process tile scheduling with SQLite resume, WCS plots, and CLI |

## Installation

Python 3.10+ is recommended:

```bash
git clone https://github.com/TerakawaYui/Volcano.git
cd Volcano
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .
```

## Quick Start

```bash
# 1. Detect radio rings on a single FITS mosaic or cube
volcano run path/to/G002.5+0.0IFx_Mosaic.fits --output outputs/g002_5 --workers 4

# 2. Batch-run an entire survey directory (uses configs/survey_beams.json for missing beam headers)
volcano run path/to/survey_dir --output outputs/survey_run --workers 4

# 3. Override maximum sky radius (arcsec) or skip diagnostic PNG rendering
volcano run path/to/GLOSTAR.fits --output outputs/glostar --max-radius-arcsec 120 --no-figures

# 4. Re-score an exported catalog with updated scoring/threshold rules (no FITS refitting needed)
volcano score outputs/g002_5/catalog.csv --config my_scoring.json --output outputs/g002_5/rescored.csv

# 5. Audit FITS headers, WCS pixel scales, and beam keywords across a directory
volcano audit path/to/survey_dir --output outputs/header_audit.csv
```

To resume an interrupted run, re-run the same `volcano run` command pointing `--output` to the existing run directory.

## Repository Layout

```text
Volcano_v7/
├── pyproject.toml          # Package metadata & `volcano` CLI entry point
├── configs/
│   ├── default.json        # All pipeline, wall, and scoring thresholds
│   └── survey_beams.json   # Verified synthesized beam overrides for archival surveys
├── src/volcano/            # Core acyclic detection & grading package
├── tests/                  # Synthetic positive/negative morphology & geometry tests
└── tools/                  # Optional standalone post-processing & analysis helpers
    ├── crossmatch/         # Multi-wavelength catalog cross-matching scripts
    ├── visual_scoring/     # Optional local Ollama VLM visual grading helpers
    └── figures/            # Publication schematic & figure scripts
```

## Outputs

Each run directory contains:

- `catalog.csv`: Deduplicated detections across `result` and `unconfirmed_result` with Galactic coordinates `(l, b)`, angular and beam-normalized radii, wall metrics, CV gains (`precision_cv_disk_gain`, `precision_cv_blob_gain`), and `quality_tier` (`gold` / `silver` / `borderline`).
- `result/` & `unconfirmed_result/`: Tier-separated sub-catalogs and 4-panel Galactic WCS + 8-sector polar profile PNGs.
- `measurements.csv`: All per-tile candidate fits and exclusion reasons.
- `manifest.json` & `configuration.json`: Resolved parameters, software versions, and run provenance.
- `envelopes/` & `state.sqlite`: Envelope scan outputs and resumable tile-level checkpoints.

## Running Tests

```bash
python tests/test_morphology_controls.py
```
