# Data

No data are distributed with this repository. The images come from the UCSD-PTGBM collection on The
Cancer Imaging Archive (https://doi.org/10.7937/fwv2-dt74); access follows the TCIA data usage policy.
Place the files below in this folder (or pass their paths on the command line). Everything in `data/`
except this file is ignored by git.

## `manifest.csv` — one row per exam (input to feature extraction and the image-based scripts)

| column | content |
|---|---|
| `case_id` | exam identifier, `<patient>_<exam number>` (the exam number gives the chronological order) |
| `t1ce`, `flair`, `dwi`, `adc`, `dsc` | paths to the co-registered NIfTI images (`dsc` = DSC-derived CBF map) |
| `cbv` | optional: path to the CBV map (for the CBV sensitivity analysis) |
| `mask` | path to the post-treatment tumor segmentation (labels 1-4; the whole lesion is every nonzero label) |

Relative paths are resolved against the folder of the manifest.

## `cohort_labels.csv` — merged into the extracted features

`case_id` (or `ID`), `patient_id`, `initial_class` (`true_progression` or `treatment_related_change`).

## `features.csv` — output of `scripts/01_extract_features.py`

One row per exam with `case_id`, `patient_id`, `initial_class` and 1223 features per sequence, named
`<sequence>__<image type>_<feature class>_<feature>` for `t1ce`, `flair`, `dwi`, `adc` and `dsc`.

## `clinical.csv` — per-exam clinical variables

One row per exam with `ID` (= `case_id`), `patient_id`, `initial_class` and the columns named under
`clinical_columns` in `config/analysis.yaml` (age, sex, MGMT, IDH, treatment-related-change subtype,
days from the last bevacizumab dose, days from initial treatment, follow-up and last radiotherapy).
The column names follow the clinical spreadsheet of the TCIA collection; edit the mapping if yours differ.
