# Volcano V7

Volcano searches radio continuum FITS images for compact rings, arcs and bilateral shells. It uses beam-convolved templates and spatial cross-validation without a training set. It reports two separate decisions for each primary candidate: whether the fitted shell passed the detection tests and how clearly the structure can be traced in the image.

## Run on one mosaic

Use Python 3.10 or newer. From the repository root, install in editable mode so the code can find the versioned configuration files.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users can instead run .\.venv\Scripts\Activate.ps1
python -m pip install -e .
volcano run field.fits --output outputs/field --workers 3
```

The reader uses the first image plane and requires a celestial WCS and a beam size. Check the selected plane before processing a cube. Supply a missing beam with `--beam-arcsec` for one file or `--beam-map` for a directory. The bundled [beam map](configs/survey_beams.json) provides overrides for known filenames.

```bash
volcano audit data --output outputs/headers.csv
volcano run data --output outputs/survey --workers 4 --no-figures
volcano run field.fits --output outputs/custom --max-radius-arcsec 45 --config overrides.json
```

A configuration override is a JSON object containing only the settings to change. Each image has its own resolved parameters and checkpoints. Use a fresh output directory when changing code or settings. Resume an interrupted run with the same inputs and settings.

## How selection works

| Stage | Implementation | Operation |
| --- | --- | --- |
| Image preparation | [I/O](src/volcano/io.py), [configuration](src/volcano/config.py), [background](src/volcano/background.py) | Determine the circularized beam, estimate the background and noise, and measure the spatial noise spectrum. |
| Candidate search | [Seeding](src/volcano/seeding.py), [detector](src/volcano/detector.py) | Match harmonic filter peaks and bright intensity islands to multilevel emission envelopes. Screen seeds with a coarse circular fit. |
| Joint fitting | [Templates](src/volcano/templates.py), [modeling](src/volcano/modeling.py) | Fit the original pixels with a local plane, compact sources and a beam-convolved shell. Compare closed rings and arc masks. Eligible seeds also receive a separate azimuthally modulated ring fit. |
| Validation | [Wall profiles and spatial folds](src/volcano/validation.py), [decisions](src/volcano/scoring.py) | Measure the rim before and after point-source subtraction. Check signal strength, wall support, background and in-sample alternatives before the final four-fold comparison. |
| Catalogs | [Pipeline](src/volcano/pipeline.py), [visual groups](src/volcano/visual.py) | Select competing fits, suppress duplicates within a mosaic, and split primary candidates by visual morphology. |

The filter radius grid scales with the beam. For recognized MeerKAT Galactic-plane mosaics the default target maximum seed radius is 60 arcsec, subject to the pixel cap and fitting margin. This is a search setting, not a cut on the final fitted radius.

For each eligible model, the final validation pools held-out squared errors across four spatial folds. The gain against an alternative is `1 - SSE_shell / SSE_alternative`. A primary fit needs a gain of at least 0.02 against both a filled disk and the better of one or two elliptical Gaussians. The comparison is conditional on the candidate and angular support selected earlier. A gain is neither a probability nor an estimate of catalog purity. Near the beam scale, inspect compact-source residuals and the stability of the competing fits.

## Reading a run

| Output | Interpretation |
| --- | --- |
| `measurements.csv` | Selected window fits after local duplicate suppression, including rejections and cross-window duplicate flags. |
| `catalog.csv` | Retained candidates after merging overlapping windows within this image. Cross-mosaic associations require a separate analysis. |
| `result/catalog.csv` | Primary candidates that pass the strong evidence and prediction criteria. |
| `result/clear/` | Primary candidates with a clearly traceable ring or arc. |
| `result/tentative/` | Primary candidates whose ring or arc morphology remains ambiguous. |
| `unconfirmed_result/catalog.csv` | Deferred fits that meet minimum evidence requirements but lack at least one primary criterion. They have no binary visual class. |
| `configuration.json`, `manifest.json`, `state.sqlite` | Resolved configuration, run metadata and checkpoint state. |

The two clarity folders contain subcatalogs and copies of the diagnostic PNGs when figures are enabled. They partition the primary catalog. Do not count these copies as additional detections.

### Morphology and clarity

The [default settings](configs/default.json) keep detection and morphology separate. The `tier` field determines catalog membership. The following annotations never promote, reject or reorder a detection.

- `morphology_score` and `quality_tier` describe evidence on the full fitted ellipse. A score of 2 (clear) requires a coherent, well-defined rim before compact-source subtraction. A score of 1 (marginal) includes partial evidence or a rim supported only after subtraction. A score of 0 (unclear) indicates insufficient coherent ridge support. See `quality_flags` for the limiting criteria.
- `visual_class` assigns primary candidates to **Clear** (`visual_score=1`) or **Tentative** (`visual_score=0`). All grade-2 candidates are clear. A marginal candidate can also be clear when the only failure is low visibility, the local two-sided contrast reaches 2.5 context scatters, and the visibility reaches 2.25 without the median brightness penalty. The recorded `visual_reason` is then `distinct_local_contrast`.

The minimum normalized cavity depth for grade 2 is 0.08 and the maximum ridge roughness is 0.24. If A and W are the longest bright and weak runs as fractions of the perimeter, the visibility calculation uses `A + 0.20 * max(W - A, 0)` in place of A. The direct length and coverage tests still use the measured fractions. The two runs need not be co-located.

### Reuse saved measurements

```bash
volcano score outputs/field/measurements.csv --output outputs/rescored.csv
volcano split-result outputs/field/result
```

Both commands accept `--config`. Scoring reuses stored fits and available fold losses. It cannot recreate missing folds, refit a different model or repeat duplicate suppression. Use `run` for those changes. `split-result` refreshes only the two clarity subdirectories of a single primary catalog, leaving the parent catalog and images intact.

Older catalogs may contain Gold, Silver or Borderline quality labels. They have no one-to-one mapping to the new morphology grades. Re-measure images lacking the required profiles. The previous binary label `low_confidence` corresponds to `tentative`.

## Check the installation

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```
