# Volcano

**Volcano** is a training-free pipeline for detecting, jointly modeling, and spatially validating compact radio rings, azimuthally modulated shells, and partial arcs in radio continuum FITS images.

It separates **statistical detection** from **visual clarity grading**:
- The main pipeline (`src/volcano/`) runs independently on each FITS image and outputs two statistical tiers—`result/` (`preferred` or `contested`) and `unconfirmed_result/`—after single-image deduplication.
- The standalone `Grading/` module runs purely on exported catalog CSVs (no FITS, SQLite, or pipeline imports) and assigns a parameter-free **empirical CDF (eCDF) percentile-rank clarity score** (`Q_pct ∈ [0, 100]`) with equal-count tertiles (`clear`, `fair`, `tentative`).

## Repository Layout

```text
Volcano/
├── src/volcano/          # Core detection, modeling, CV validation, single-FITS dedup
├── configs/              # Frozen default configuration and survey beam overrides
├── Grading/              # Decoupled eCDF tertile clarity grading & ablation scripts
├── figures/              # Publication figure scripts and Section 3 plotting notebook
├── tests/                # Core unit tests (config, scoring, dedup, eCDF grading)
├── run.py                # Local CLI launcher without package installation
├── pyproject.toml
└── requirements.txt
```

## Quick Start

Requires Python 3.10+.

```bash
python -m pip install -e .

# Detect radio rings and arcs in a single mosaic or survey directory
volcano run field.fits --output outputs/field --workers 3

# Audit FITS headers and beam metadata
volcano audit path/to/fits_dir --output outputs/headers.csv

# Apply decoupled eCDF tertile clarity grading to exported catalog CSV(s)
python Grading/grade_ecdf.py \
  --input outputs/field/result/catalog.csv \
  --out outputs/field/grading
```

## Pipeline Overview

1. **Background & Noise Characterization** (`background.py`): estimates local background and scatter maps (`Z`), masks bright emission, and measures the 2D noise power spectrum via autocorrelation.
2. **Candidate Proposals & Joint Shell Modeling** (`seeding.py`, `templates.py`, `modeling.py`): proposes seeds from multi-scale harmonic filters and intensity islands, then jointly fits the unsmoothed image with a local plane, compact sources, and beam-convolved templates across four families (`uniform ring`, `modulated ring`, `single arc`, and `bilateral arcs`).
3. **Validation & Model Selection** (`validation.py`, `scoring.py`): checks outward radial profiles before and after compact-source subtraction and performs 4-fold spatial-block cross-validation against filled-disk and 1G/2G Gaussian controls to label accepted detections as `preferred` or `contested`.
4. **Single-Image Deduplication** (`dedup.py`): suppresses duplicate fits within a single FITS image using center/rim overlap combined with similar-scale beam-convolved elliptical-ring cosine similarity (`r_min / r_max ≥ 0.70`, `conv_cos ≥ 0.45`). Cross-mosaic deduplication during multi-survey catalog assembly is handled separately downstream.

## Decoupled Clarity Grading (`Grading/`)

See [`Grading/README.md`](Grading/README.md) for details on the six native, dimensionless catalog indicators, empirical percentile-rank score `Q_pct`, equal-count tertile labels (`clear`, `fair`, `tentative`), optional HTML gallery builder, and leave-one-out / orthogonality ablation script.

## Figures & Notebooks (`figures/`)

- `plot_volcano_flow_unified.py`: publication pipeline schematic.
- `plot_window_bg_schematic.py`: sliding-window background standardization schematic.
- `section3_results_figures.ipynb`: notebook reproducing results figures and summary tables.

## Tests

```bash
python -m pytest -q
```
