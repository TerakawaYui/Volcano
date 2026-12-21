# Volcano V8

Volcano searches radio continuum FITS images for compact rings and arcs. It fits beam-convolved templates and compares predictions on held-out pixels. A detection identifies a feature in the image. Its astrophysical origin requires independent evidence.

## Run the full search

Use Python 3.10 or newer in a fresh environment. Run these commands from the repository root.

```bash
python -m pip install -e .
python run.py run field.fits --output outputs/field --workers 4
```

The installed command is `volcano-v8`. To run directly from a checkout, you can install dependencies with `python -m pip install -r requirements.txt` and use `python run.py`.

```bash
python run.py audit data --output outputs/headers.csv
python run.py run data --output outputs/survey --workers 4
python run.py run field.fits --output outputs/custom --max-radius-arcsec 45 --config overrides.json --no-figures
```

The reader uses the first spatial plane. Check the selected plane, celestial WCS and beam before processing a cube. The audit reports header beams and a first-plane length check. For missing beam metadata, the search consults the [bundled beam map](configs/survey_beams.json). Use `--beam-arcsec` for a single image or `--beam-map` for a custom map.

Directory runs process images in sequence and parallelize work within an image. See `archive_status.csv` for per-image outcomes. Resume with the same inputs, code, settings and output directory. Use a new output directory when changing inputs, code or settings.

## Detection algorithm

| Stage | Implementation | Operation |
| --- | --- | --- |
| Image preparation | [I/O](src/volcano/io.py), [configuration](src/volcano/config.py), [background](src/volcano/background.py) | Read the image, circularize the beam, and estimate the local background, noise and noise power spectrum. |
| Candidate search | [Seeding](src/volcano/seeding.py), [detector](src/volcano/detector.py) | Match harmonic filter peaks and connected intensity islands to emission envelopes. Screen seeds with a coarse circular fit. |
| Forward modeling | [Templates](src/volcano/templates.py), [modeling](src/volcano/modeling.py) | Fit full rings and arcs with a local background and compact components. The optional modulated full-ring fit omits compact components at this stage. |
| Validation | [Rim profiles and spatial folds](src/volcano/validation.py), [selection](src/volcano/scoring.py) | Measure rim support before and after compact-source subtraction. Compare eligible shells with a disk and one or two elliptical Gaussians in four spatial folds. |
| Catalog production | [Merging](src/volcano/dedup.py), [pipeline](src/volcano/pipeline.py), [grades](src/volcano/visual.py) | Merge repeated measurements within each mosaic and export the selected candidates and diagnostic images. |

The final comparison sums held-out squared errors over the four folds. Each gain is `1 - SSE_shell / SSE_control`. The Gaussian control uses the smaller of the two total errors. If the stored compact-source list is empty, the final comparison includes a beam profile at the seed centre in all models.

Under the [default settings](configs/default.json), **preferred** fits improve on both controls by at least 2%. **Contested** fits within the allowed gain range must pass stricter tests of continuity, contrast and roughness to enter the selected sample. Use `cv_preferred` to select the preferred subset. These gains are conditional on earlier candidate selection and do not measure catalog purity.

Only admitted candidates receive a morphology grade. **Clear** requires a bright fraction of at least 0.45, a longest bright run of at least 0.25 of the circumference and a relative cavity depth of at least 0.08. Other admitted detections are **tentative**. The grade does not affect admission or duplicate priority.

## Reading a run

| Output | Contents |
| --- | --- |
| `measurements.csv` | Window fits after local suppression. Compare `tier` with `final_tier` to identify cross-window repeats. |
| `duplicate/catalog.csv` | Mapping from repeated measurements to retained representatives. |
| `catalog.csv` | Retained candidates, including unconfirmed entries. |
| `result/catalog.csv` | Admitted representatives. The clear and tentative subfolders partition this catalog. |
| `unconfirmed_result/catalog.csv` | Measurable candidates that failed at least one admission test. |
| `configuration.json`, `manifest.json`, `state.sqlite` | Resolved parameters, run metadata and checkpoint state. |

## Reusing earlier fits

```bash
python run.py replay outputs/v7-field --output outputs/v8-replay --workers 4
python run.py split-result outputs/field/result
```

Replay requires a complete compatible V7 checkpoint and access to the original FITS file. It reevaluates retained fits and cannot recover discarded seeds or alternative local models. Use `run` for a fresh search. The `split-result` command refreshes the morphology folders without changing membership.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

