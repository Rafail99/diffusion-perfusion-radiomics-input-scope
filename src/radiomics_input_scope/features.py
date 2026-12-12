"""Radiomic feature extraction.

Per exam and sequence: the ROI mask is resampled to 1 mm isotropic (nearest neighbour) and binarized;
structural images (T1CE, FLAIR) are N4 bias-field corrected, diffusion and perfusion maps are not;
each image is resampled to the mask grid (B-spline) and z-scored within the ROI; PyRadiomics features
are then computed with the YAML parameter file. Output columns are named `<sequence>__<feature>`.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics.featureextractor import RadiomicsFeatureExtractor


logging.getLogger("radiomics").setLevel(logging.ERROR)
logging.getLogger("pykwalify").setLevel(logging.ERROR)

DEFAULT_SEQUENCES = ("t1ce", "flair", "dwi", "adc", "dsc")
# Diffusion and perfusion maps are not bias-field corrected.
DIFFUSION_PERFUSION_SEQUENCES = {"adc", "asl", "dsc", "cbf", "cbv", "perfusion", "dwi"}
TARGET_SPACING = (1.0, 1.0, 1.0)
ISOTROPY_TOLERANCE_MM = 1e-3
METADATA_PREFIX = "diagnostics_"


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {', '.join(missing)}")


def resolve_path(value: object, manifest_dir: Path) -> Path | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    return path.resolve()


def is_nonempty_file(path: Path | None) -> bool:
    return bool(path and path.is_file() and path.stat().st_size > 0)


def is_isotropic_1mm(image: sitk.Image, tol: float = ISOTROPY_TOLERANCE_MM) -> bool:
    sx, sy, sz = image.GetSpacing()
    return (
        abs(sx - 1.0) <= tol
        and abs(sy - 1.0) <= tol
        and abs(sz - 1.0) <= tol
        and abs(sx - sy) <= tol
        and abs(sy - sz) <= tol
    )


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and a.GetSpacing() == b.GetSpacing()
        and a.GetOrigin() == b.GetOrigin()
        and a.GetDirection() == b.GetDirection()
    )


def resample_image(
    image: sitk.Image,
    *,
    spacing: tuple[float, float, float] | None = None,
    size: list[int] | None = None,
    origin: tuple[float, ...] | None = None,
    direction: tuple[float, ...] | None = None,
    is_label: bool = False,
) -> sitk.Image:
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    if spacing is None:
        spacing = original_spacing
    if size is None:
        size = [
            int(round(osz * ospc / nspc))
            for osz, ospc, nspc in zip(original_size, original_spacing, spacing)
        ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline)
    resampler.SetOutputSpacing(spacing)
    resampler.SetSize(size)
    resampler.SetOutputOrigin(origin if origin is not None else image.GetOrigin())
    resampler.SetOutputDirection(direction if direction is not None else image.GetDirection())
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(image)


def resample_to_ref(image: sitk.Image, ref: sitk.Image, *, is_label: bool = False) -> sitk.Image:
    return resample_image(
        image,
        spacing=ref.GetSpacing(),
        size=list(ref.GetSize()),
        origin=ref.GetOrigin(),
        direction=ref.GetDirection(),
        is_label=is_label,
    )


def load_mask(path: Path, label: int | None = None) -> sitk.Image:
    """Binary ROI on a 1 mm isotropic grid: every nonzero label (whole lesion), or only `label`."""
    mask = sitk.ReadImage(str(path))
    if not is_isotropic_1mm(mask):
        mask = resample_image(mask, spacing=TARGET_SPACING, is_label=True)
    mask = sitk.Cast(mask > 0 if label is None else mask == label, sitk.sitkUInt8)
    if int(np.count_nonzero(sitk.GetArrayFromImage(mask))) == 0:
        raise ValueError(f"Empty mask after binarization/resampling: {path}")
    return mask


def n4_bias_correction(image: sitk.Image, mask_on_image_grid: sitk.Image | None) -> sitk.Image:
    image = sitk.Cast(image, sitk.sitkFloat32)
    if mask_on_image_grid is None:
        mask_on_image_grid = sitk.OtsuThreshold(image, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    return corrector.Execute(image, sitk.Cast(mask_on_image_grid, sitk.sitkUInt8))


def zscore_within_mask(image: sitk.Image, mask: sitk.Image) -> sitk.Image:
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    msk = sitk.GetArrayFromImage(mask) > 0
    if int(msk.sum()) == 0:
        return image

    vals = arr[msk]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd <= 1e-6:
        sd = 1.0
    arr = (arr - mu) / sd
    arr[~np.isfinite(arr)] = 0.0

    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(image)
    return out


def preprocess_image(
    image_path: Path,
    sequence: str,
    mask: sitk.Image,
    *,
    apply_n4: bool,
    apply_zscore: bool,
) -> sitk.Image:
    image = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    sequence_key = sequence.lower()

    if apply_n4 and sequence_key not in DIFFUSION_PERFUSION_SEQUENCES:
        mask_for_n4 = mask if same_grid(image, mask) else resample_to_ref(mask, image, is_label=True)
        image = n4_bias_correction(image, mask_for_n4)

    if same_grid(image, mask):
        image_on_mask = image
    else:
        image_on_mask = resample_to_ref(image, mask, is_label=False)

    if apply_zscore:
        image_on_mask = zscore_within_mask(image_on_mask, mask)

    return image_on_mask


def clean_features(raw_features: dict[str, object], keep_diagnostics: bool) -> dict[str, object]:
    clean: dict[str, object] = {}
    for key, value in raw_features.items():
        if not keep_diagnostics and key.startswith(METADATA_PREFIX):
            continue
        if isinstance(value, (int, float, np.floating, np.integer)):
            clean[key] = float(value)
        else:
            clean[key] = value
    return clean


def load_cohort_labels(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    labels = pd.read_csv(path)
    if "case_id" not in labels.columns:
        if "ID" in labels.columns:
            labels = labels.rename(columns={"ID": "case_id"})
        else:
            raise ValueError("Cohort labels must contain case_id or ID.")
    labels["case_id"] = labels["case_id"].astype(str)
    return labels


def enrich_manifest_with_labels(manifest: pd.DataFrame, labels: pd.DataFrame | None) -> pd.DataFrame:
    if labels is None:
        return manifest
    if "case_id" not in manifest.columns:
        raise ValueError("Manifest must contain case_id before cohort labels can be merged.")
    label_cols = [
        col
        for col in (
            "case_id",
            "patient_id",
            "initial_class",
            "final_class",
            "included_in_modeling",
            "exclusion_reason",
            "negative_change_dx",
        )
        if col in labels.columns
    ]
    if any(col in manifest.columns for col in label_cols if col != "case_id"):
        # Metadata already present in the manifest takes precedence.
        return manifest
    return manifest.merge(labels[label_cols], on="case_id", how="left")


def extract_case(
    row: pd.Series,
    manifest_dir: Path,
    extractor: RadiomicsFeatureExtractor,
    sequences: list[str],
    *,
    allow_missing_sequences: bool,
    keep_diagnostics: bool,
    apply_n4: bool,
    apply_zscore: bool,
    mask_label: int | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    case_id = str(row["case_id"])
    mask_path = resolve_path(row["mask"], manifest_dir)
    if not is_nonempty_file(mask_path):
        raise FileNotFoundError(f"Missing mask for case {case_id}: {mask_path}")

    mask = load_mask(mask_path, mask_label)
    features: dict[str, object] = {
        "case_id": case_id,
        "roi": "whole_lesion" if mask_label is None else f"label_{mask_label}",
    }

    for optional_col in (
        "patient_id",
        "initial_class",
        "final_class",
        "included_in_modeling",
        "exclusion_reason",
        "negative_change_dx",
    ):
        if optional_col in row.index and not pd.isna(row[optional_col]):
            features[optional_col] = row[optional_col]

    availability_rows: list[dict[str, object]] = []
    for sequence in sequences:
        image_path = resolve_path(row.get(sequence), manifest_dir)
        present = is_nonempty_file(image_path)
        availability = {
            "case_id": case_id,
            "sequence": sequence,
            "present": int(present),
            "extracted": 0,
            "path": str(image_path) if image_path else "",
            "message": "",
        }

        if not present:
            availability["message"] = "missing"
            availability_rows.append(availability)
            if allow_missing_sequences:
                continue
            raise FileNotFoundError(f"Missing {sequence} image for case {case_id}: {image_path}")

        try:
            image = preprocess_image(
                image_path=image_path,
                sequence=sequence,
                mask=mask,
                apply_n4=apply_n4,
                apply_zscore=apply_zscore,
            )
            raw_features = extractor.execute(image, mask)
            for feature_name, value in clean_features(raw_features, keep_diagnostics).items():
                features[f"{sequence}__{feature_name}"] = value
            availability["extracted"] = 1
        except Exception as exc:
            availability["message"] = str(exc)
            availability_rows.append(availability)
            if allow_missing_sequences:
                logging.exception("Failed %s for case %s", sequence, case_id)
                continue
            raise

        availability_rows.append(availability)

    return features, availability_rows


def write_availability(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "sequence", "present", "extracted", "path", "message"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
