# Grading (Decoupled eCDF Clarity Scoring)

Standalone post-detection visual clarity grading for **Volcano**. It has **no dependencies** on `src/volcano`, FITS images, or SQLite checkpoints—only the catalog CSV exported by the main pipeline is required.

## Method: Parameter-Free eCDF Percentile-Rank Mean + Tertiles

Six complementary, dimensionless, survey-independent native catalog columns are mapped to their mid-rank empirical cumulative percentile rank $F_k(x_k) \in [0, 1]$ across the catalog and averaged equally:

$$Q_{\rm pct} = \frac{100}{6}\sum_{k=1}^{6} F_k(x_k) \in [0, 100]$$

| Component | Catalog Column | Direction | Transform |
| --- | --- | --- | --- |
| `f_smooth` | `original_roughness` | Lower is clearer | Negated |
| `f_cont` | `original_weak_arc_beams` | Higher is clearer | None |
| `f_wall` | `original_wall_fraction` | Higher is clearer | None |
| `f_round` | `q` | Higher is clearer | None |
| `f_snr` | `full_circle_snr` | Higher is clearer | $\log_{10}(\max[1, \mathrm{SNR}])$ |
| `f_cavity` | `relative_depth` | Higher is clearer | None |

Convenience three-tier labels (`clear`, `fair`, `tentative`) are assigned by equal-count tertiles (`P33.3` and `P66.7` of `Q_pct`). The continuous `Q_pct` score is retained in the output catalog for custom threshold selection. This grading is strictly decoupled from statistical admission (`result` / `unconfirmed_result`, `cv_status`).

## Usage

```bash
python Grading/grade_ecdf.py \
  --input path/to/result_catalog.csv \
  --out path/to/graded_outputs/

# Optional: run leave-one-out and orthogonality ablation
python Grading/ablation_grading.py \
  --catalog path/to/result_catalog.csv \
  --human-labels path/to/blind_labels.csv \
  --out path/to/ablation_outputs/
```
