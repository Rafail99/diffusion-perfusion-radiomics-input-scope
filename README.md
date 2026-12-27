# Diffusion–Perfusion Versus All-Sequence Radiomic Input for Distinguishing Tumor-Positive Disease from Treatment-Related Change

Analysis code for the article *Diffusion–Perfusion Versus All-Sequence Radiomic Input for Distinguishing
Tumor-Positive Disease from Treatment-Related Change: An Internal Held-Out Validation Study* (Biomedicines,
accepted).

The study asks whether a narrow diffusion–perfusion input (ADC + DSC-derived CBF) distinguishes tumor-positive
disease from treatment-related change after treatment for high-grade glioma as well as broader inputs (DWI + ADC + DSC, and
all five sequences: T1CE, FLAIR, DWI, ADC, DSC). Radiomic features are extracted from the whole post-treatment
lesion. Patients are split once into a development set and a held-out set (70/30, stratified, seed 42). All
modeling choices are made on the development set with patient-grouped 5-fold cross-validation: a
feature-selection grid (Mann–Whitney U, Benjamini–Hochberg FDR, per-sequence cap, mRMR, permutation importance),
then 17 classifier families tuned with Optuna (100 trials each). The winner of each configuration is refitted on
the development set and evaluated once on the held-out set at the patient level (maximum probability over a
patient's exams). Sensitivity analyses cover single-sequence ablations, a common feature-selection parameter
set, CBV in place of CBF, an enhancing-tumor-only ROI, nested cross-validation and 20 pipeline seeds; the locked
models are further analysed for calibration, operating points, decision curves, a simple physiologic benchmark,
clinical models and subgroups.

## Requirements

- Python 3.11
- Analysis: `requirements.txt` (exact versions; scikit-learn 1.8.0, Optuna 5.1.0, SHAP 0.51.0, statsmodels 0.15.0)
- Feature extraction: `requirements-extraction.txt` (PyRadiomics pinned to commit `8ed5793`, SimpleITK 2.5.5),
  installed in a separate environment

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .

python3.11 -m venv .venv-extract
.venv-extract/bin/pip install -r requirements-extraction.txt
.venv-extract/bin/pip install --no-deps -e .
```

## Data

The images are the UCSD-PTGBM collection on The Cancer Imaging Archive (TCIA): https://doi.org/10.7937/fwv2-dt74.
Please cite the dataset article: Gagnon et al., *Scientific Data*, 2026. No data, features, predictions or
identifiers are included here. `data/README.md` describes the files the scripts expect (image manifest, cohort
labels, clinical table) and the format of the feature table.

## Running the analysis

All commands are run from the repository root. Settings (seed, grids, trials, bootstrap sizes, file paths) are in
`config/analysis.yaml`; any path can be overridden on the command line (`--feature-table`, `--clinical-table`,
`--image-manifest`, `--output-dir`, `--figure-dir`, `--n-jobs`). Results are written to `outputs/` and figures to
`figures/`.

### 1. Extract features (extraction environment)

```bash
# whole lesion, five sequences
.venv-extract/bin/python scripts/01_extract_features.py --manifest data/manifest.csv \
    --cohort-labels data/cohort_labels.csv --out data/features.csv

# segmentation-label check; lists exams without a usable enhancing-tumor ROI
.venv/bin/python scripts/02_check_segmentation_labels.py

# raw CBF / ADC / volume values for the physiologic benchmark
.venv/bin/python scripts/03_extract_physiologic_values.py

# CBV features and the table with CBV in place of CBF
.venv-extract/bin/python scripts/01_extract_features.py --manifest data/manifest.csv --sequences cbv \
    --out outputs/cbv/features_cbv_only.csv
.venv/bin/python scripts/04_build_cbv_table.py --cbv-features outputs/cbv/features_cbv_only.csv

# enhancing tumor only (label 3)
.venv-extract/bin/python scripts/01_extract_features.py --manifest data/manifest.csv --mask-label 3 \
    --exclude-cases outputs/enhancing/excluded_exams.txt --cohort-labels data/cohort_labels.csv \
    --out outputs/enhancing/features_label3_raw.csv
.venv/bin/python scripts/05_build_enhancing_table.py --enhancing-features outputs/enhancing/features_label3_raw.csv
```

The extraction can be split over several manifest chunks run in parallel; pass all chunk outputs to the table
builders.

### 2. Main analysis

```bash
.venv/bin/python scripts/06_split.py
.venv/bin/python scripts/07_train_main_models.py
.venv/bin/python scripts/14_locked_analyses.py
```

### 3. Sensitivity analyses

```bash
.venv/bin/python scripts/08_ablations.py
.venv/bin/python scripts/09_common_feature_selection.py
.venv/bin/python scripts/10_cbv_models.py
.venv/bin/python scripts/11_enhancing_roi_models.py
.venv/bin/python scripts/12_nested_cv.py
.venv/bin/python scripts/13_seed_stability.py
```

`09`, `12` and `14` read the main models from `outputs/main/`, so run `07` first.

### 4. Tables and figures

```bash
.venv/bin/python scripts/15_tables.py
.venv/bin/python scripts/16_figures.py
```

`15_tables.py` needs `outputs/locked_analyses/`; `16_figures.py` needs the tables and the image manifest.

## Outputs

| Script | Output | Content |
|---|---|---|
| `06_split.py` | `outputs/split/` | split composition |
| `07_train_main_models.py` | `outputs/main/` | feature-selection grids, Optuna trials, out-of-fold and held-out predictions of all 17 families, winners with bootstrap CIs (`summary.json`), SHAP sequence shares |
| `08_ablations.py` | `outputs/ablations/` | DSC, ADC, DWI, T1CE and T1CE+FLAIR models |
| `09_common_feature_selection.py` | `outputs/common_fs_adcdsc_set/`, `outputs/common_fs_all5_set/` | the three configurations with one common feature-selection parameter set |
| `10_cbv_models.py` | `outputs/cbv/` | configurations with CBV in place of CBF |
| `11_enhancing_roi_models.py` | `outputs/enhancing_roi/` | configurations from the enhancing-tumor ROI |
| `12_nested_cv.py` | `outputs/nested_cv/` | nested versus non-nested cross-validated AUC |
| `13_seed_stability.py` | `outputs/seed_stability/` | all 20 seeds and their summary |
| `14_locked_analyses.py` | `outputs/locked_analyses/` | held-out AUCs with CIs, paired bootstrap comparisons with Holm correction, calibration (slope, intercept, Brier and Brier skill, ICI, O:E, with CIs), operating points, decision curves, development-vs-held-out AUC, physiologic benchmark, clinical models, first exam, subgroup |
| `15_tables.py` | `outputs/tables/` | Table 1 (development vs held-out), treatment-related-change subtypes, follow-up, misclassified patients, supplementary feature-selection, hyperparameter and search-space tables |
| `16_figures.py` | `figures/` | Figure 2 (ROC, calibration, decision curves), Figures 4–5 (misclassified held-out patients), Figure 6 (SHAP); Figures 1 and 3 of the article are not produced by this script |

## Runtime and reproducibility

Every random step uses seed 42 (split, cross-validation folds, inner hold-out, random forests, Optuna TPE sampler,
estimators, bootstrap); `13_seed_stability.py` varies only the pipeline seed (1–20) and keeps the split and
bootstrap at 42. BLAS/OpenMP use one thread per worker; results do not depend on the number of workers. There is
no class weighting and no resampling.

Approximate run times with 16 workers on an Apple M-series machine: one model run of three configurations
(scripts 07, 10, 11, each half of 09) about 4 minutes; locked analyses about 5 minutes; nested cross-validation
about 15 minutes; seed stability about 1.5 hours; feature extraction several hours for the whole cohort.

## Citation

If you use this code, please cite:

> Christodoulou RC, et al. Diffusion–Perfusion Versus All-Sequence Radiomic Input for Distinguishing Tumor-Positive
> Disease from Treatment-Related Change: An Internal Held-Out Validation Study. *Biomedicines* (accepted).

and the dataset (Gagnon et al., *Scientific Data*, 2026; https://doi.org/10.7937/fwv2-dt74). See `CITATION.cff`.

## License

MIT (see `LICENSE`).

## Contact

Rafail C. Christodoulou — rafail99@stanford.edu
