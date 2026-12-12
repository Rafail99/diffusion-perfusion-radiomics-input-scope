"""Extract radiomic features for every exam of an image manifest.

Whole-lesion ROI (all nonzero labels), the five main sequences:
    python scripts/01_extract_features.py --manifest data/manifest.csv --out data/features.csv \
        --cohort-labels data/cohort_labels.csv

CBV instead of CBF (manifest column `cbv`):
    python scripts/01_extract_features.py --manifest data/manifest.csv --sequences cbv \
        --out outputs/cbv/features_cbv_only.csv

Enhancing tumor only (segmentation label 3), excluding exams listed by 02_check_segmentation_labels.py:
    python scripts/01_extract_features.py --manifest data/manifest.csv --mask-label 3 \
        --exclude-cases outputs/enhancing/excluded_exams.txt --out outputs/enhancing/features_label3_raw.csv \
        --cohort-labels data/cohort_labels.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from radiomics.featureextractor import RadiomicsFeatureExtractor

from radiomics_input_scope import features as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True,
                        help="CSV with case_id, one column of image paths per sequence, and mask.")
    parser.add_argument("--params", default="config/pyradiomics.yaml", help="PyRadiomics YAML parameter file.")
    parser.add_argument("--out", required=True, help="Output feature CSV.")
    parser.add_argument("--availability-out", help="Availability/QC CSV (default: OUT with .availability.csv).")
    parser.add_argument("--cohort-labels", help="CSV with case_id (or ID), patient_id and initial_class to merge.")
    parser.add_argument("--sequences", nargs="+", default=list(F.DEFAULT_SEQUENCES),
                        help="Manifest image columns to extract.")
    parser.add_argument("--mask-label", type=int, help="Use only this segmentation label (default: all nonzero).")
    parser.add_argument("--exclude-cases", help="Text file with one case_id per line to skip.")
    parser.add_argument("--allow-missing-sequences", action="store_true",
                        help="Extract available sequences and record missing ones instead of failing a case.")
    parser.add_argument("--keep-diagnostics", action="store_true", help="Keep PyRadiomics diagnostics columns.")
    parser.add_argument("--disable-n4", action="store_true", help="Skip N4 bias correction for all sequences.")
    parser.add_argument("--disable-zscore", action="store_true", help="Skip z-scoring within the ROI.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    manifest_path = Path(args.manifest).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    availability_path = (Path(args.availability_out).expanduser().resolve() if args.availability_out
                         else out_path.with_suffix(".availability.csv"))

    manifest = pd.read_csv(manifest_path)
    manifest["case_id"] = manifest["case_id"].astype(str)
    F.require_columns(manifest, ("case_id", "mask", *args.sequences))
    if args.exclude_cases:
        excluded = {line.strip() for line in Path(args.exclude_cases).read_text().splitlines() if line.strip()}
        manifest = manifest[~manifest.case_id.isin(excluded)].reset_index(drop=True)
    labels = F.load_cohort_labels(Path(args.cohort_labels).expanduser().resolve() if args.cohort_labels else None)
    manifest = F.enrich_manifest_with_labels(manifest, labels)

    extractor = RadiomicsFeatureExtractor(str(Path(args.params).expanduser().resolve()), enableCExtensions=True)
    extractor.settings["label"] = 1

    feature_rows, availability_rows, failures = [], [], []
    for index, row in manifest.iterrows():
        case_id = row["case_id"]
        logging.info("Extracting %s (%s/%s)", case_id, index + 1, len(manifest))
        try:
            features, availability = F.extract_case(
                row=row, manifest_dir=manifest_path.parent, extractor=extractor, sequences=list(args.sequences),
                allow_missing_sequences=args.allow_missing_sequences, keep_diagnostics=args.keep_diagnostics,
                apply_n4=not args.disable_n4, apply_zscore=not args.disable_zscore, mask_label=args.mask_label)
            feature_rows.append(features)
            availability_rows.extend(availability)
        except Exception as exc:  # keep going; failures are written to a separate file
            logging.exception("Failed case %s", case_id)
            failures.append(f"{case_id}: {exc}")

    if not feature_rows:
        raise RuntimeError("No cases were extracted successfully.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feature_rows).to_csv(out_path, index=False)
    F.write_availability(availability_path, availability_rows)
    logging.info("Wrote %s feature rows to %s", len(feature_rows), out_path)
    if failures:
        failure_path = out_path.with_suffix(".failures.txt")
        failure_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        logging.warning("Wrote %s failures to %s", len(failures), failure_path)


if __name__ == "__main__":
    main()
