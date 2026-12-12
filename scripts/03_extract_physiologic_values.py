"""Raw physiologic values within the whole-lesion mask (label > 0), for the simple physiologic benchmark.

The radiomic first-order features are z-scored within the mask and carry no absolute level, so the
benchmark uses unnormalized values per exam: mean CBF, mean ADC, 5th-percentile ADC and lesion volume (mL).
Images are used on their native grid; an image that is not on the mask grid is resampled to it (linear).

    python scripts/03_extract_physiologic_values.py --image-manifest data/manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
import SimpleITK as sitk
from joblib import Parallel, delayed

from radiomics_input_scope.config import add_common_arguments, n_jobs, settings_from_args


def on_mask_grid(image: sitk.Image, reference: sitk.Image) -> tuple[sitk.Image, bool]:
    same = (image.GetSize() == reference.GetSize() and image.GetSpacing() == reference.GetSpacing()
            and image.GetOrigin() == reference.GetOrigin() and image.GetDirection() == reference.GetDirection())
    if same:
        return image, False
    return sitk.Resample(image, reference, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32), True


def exam_values(row: pd.Series) -> dict:
    segmentation = sitk.ReadImage(row["mask"])
    lesion = sitk.GetArrayFromImage(segmentation) > 0
    out = {"case_id": row["case_id"], "n_voxels": int(lesion.sum()),
           "lesion_volume_ml": float(lesion.sum() * np.prod(segmentation.GetSpacing()) / 1000.0)}
    for key, column in (("cbf", "dsc"), ("adc", "adc")):
        image, resampled = on_mask_grid(sitk.ReadImage(row[column], sitk.sitkFloat32), segmentation)
        values = sitk.GetArrayFromImage(image)[lesion]
        out[f"{key}_resampled"] = resampled
        out[f"{key}_n_nonfinite"] = int((~np.isfinite(values)).sum())
        values = values[np.isfinite(values)]
        if key == "cbf":
            out["mean_cbf"] = float(values.mean())
        else:
            out["mean_adc"] = float(values.mean())
            out["min_adc_p5"] = float(np.percentile(values, 5))
    return out


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    manifest = pd.read_csv(settings["paths"]["image_manifest"])
    table = pd.DataFrame(Parallel(n_jobs=min(6, n_jobs(settings)))(
        delayed(exam_values)(row) for _, row in manifest.iterrows()))
    out = Path(settings["paths"]["physiologic_values"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.describe().T.round(3).to_string())
    print("resampled to the mask grid (CBF, ADC):", int(table.cbf_resampled.sum()), int(table.adc_resampled.sum()))


if __name__ == "__main__":
    main()
