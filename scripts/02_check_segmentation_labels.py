"""Check the post-treatment segmentation labels on every exam and list exams without a usable
enhancing-tumor ROI.

Label convention: 1 = non-enhancing tumor core, 2 = surrounding non-enhancing FLAIR hyperintensity,
3 = enhancing tumor, 4 = resection cavity. Per exam and label: voxel count, median T1CE and median
FLAIR relative to the whole-brain median (brain = nonzero T1CE voxels). Expected: label 3 brightest on
T1CE, label 4 darkest on FLAIR. Exams with an empty or < 20-voxel label 3 are written to
`excluded_exams.txt` for the enhancing-only extraction.

    python scripts/02_check_segmentation_labels.py --image-manifest data/manifest.csv
"""
from __future__ import annotations

import argparse
import json

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from radiomics_input_scope.config import add_common_arguments, n_jobs, output_dir, save_json, settings_from_args

MIN_VOXELS = 20


def label_statistics(row: pd.Series) -> dict:
    segmentation = sitk.GetArrayFromImage(sitk.ReadImage(row["mask"]))
    out = {"case_id": row["case_id"]}
    for sequence in ("t1ce", "flair"):
        image = sitk.GetArrayFromImage(sitk.ReadImage(row[sequence], sitk.sitkFloat32))
        if image.shape != segmentation.shape:
            raise ValueError(f"{row['case_id']}: {sequence} and mask grids differ")
        if sequence == "t1ce":
            brain = image > 0
        reference = float(np.median(image[brain]))
        for label in (1, 2, 3, 4):
            voxels = segmentation == label
            if sequence == "t1ce":
                out[f"n_vox_label{label}"] = int(voxels.sum())
            out[f"{sequence}_ratio_label{label}"] = float(np.median(image[voxels]) / reference) if voxels.sum() else np.nan
    return out


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    manifest = pd.read_csv(settings["paths"]["image_manifest"])
    table = pd.DataFrame(Parallel(n_jobs=min(6, n_jobs(settings)))(
        delayed(label_statistics)(row) for _, row in manifest.iterrows()))
    out = output_dir(settings, "enhancing")
    table.to_csv(out / "label_check_per_exam.csv", index=False)

    t1ce = table[[f"t1ce_ratio_label{l}" for l in (1, 2, 3, 4)]]
    flair = table[[f"flair_ratio_label{l}" for l in (1, 2, 3, 4)]]
    present = table[[f"n_vox_label{l}" for l in (1, 2, 3, 4)]].gt(0)
    brightest = t1ce.idxmax(axis=1).str[-1].astype(float)
    empty = table.loc[table.n_vox_label3 == 0, "case_id"].tolist()
    small = table.loc[(table.n_vox_label3 > 0) & (table.n_vox_label3 < MIN_VOXELS), "case_id"].tolist()
    summary = {
        "n_exams": len(table),
        "exams_with_label_present": {l: int(present[f"n_vox_label{l}"].sum()) for l in (1, 2, 3, 4)},
        "median_t1ce_ratio_by_label": t1ce.median().round(3).to_dict(),
        "median_flair_ratio_by_label": flair.median().round(3).to_dict(),
        "label3_brightest_on_t1ce": int((brightest == 3).sum()),
        "label3_brightest_on_t1ce_denominator": int(table.n_vox_label3.gt(0).sum()),
        "label4_darkest_on_flair_when_present":
            int((flair.idxmin(axis=1).str[-1].astype(float) == 4)[table.n_vox_label4 > 0].sum()),
        "label4_present": int((table.n_vox_label4 > 0).sum()),
        "label3_empty": empty,
        f"label3_lt{MIN_VOXELS}_voxels_nonempty": small,
        "exams_label3_not_brightest": table.loc[(brightest != 3) & table.n_vox_label3.gt(0), "case_id"].tolist(),
    }
    save_json(summary, out / "label_check_summary.json")
    (out / "excluded_exams.txt").write_text("".join(f"{c}\n" for c in empty + small))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1))
    print(f"{len(empty) + len(small)} exams excluded from the enhancing-only extraction")


if __name__ == "__main__":
    main()
