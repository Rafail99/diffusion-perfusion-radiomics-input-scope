"""The three main configurations with features from the enhancing-tumor ROI only (segmentation label 3;
table from 05_build_enhancing_table.py). Exams without a usable label-3 ROI are absent; the patient
split is still taken from the full cohort. Output: outputs/enhancing_roi/.

    python scripts/11_enhancing_roi_models.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse

import radiomics_input_scope  # noqa: F401  (thread limits)
from radiomics_input_scope.config import add_common_arguments, settings_from_args
from radiomics_input_scope.runs import train_and_explain


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--enhancing-table", help="Override paths.enhancing_feature_table.")
    args = parser.parse_args()
    settings = settings_from_args(args)
    train_and_explain(settings, "enhancing_roi", settings["configurations"],
                      table_path=args.enhancing_table or settings["paths"]["enhancing_feature_table"])


if __name__ == "__main__":
    main()
