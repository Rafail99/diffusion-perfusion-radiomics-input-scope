"""The three main configurations with CBV in place of DSC-CBF (table from 04_build_cbv_table.py).
Output: outputs/cbv/.

    python scripts/10_cbv_models.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse

import radiomics_input_scope  # noqa: F401  (thread limits)
from radiomics_input_scope.config import add_common_arguments, settings_from_args
from radiomics_input_scope.runs import train_and_explain

CBV_CONFIGURATIONS = {"ADC+CBV": ["adc", "cbv"], "DWI+ADC+CBV": ["dwi", "adc", "cbv"],
                      "All5_CBV": ["t1ce", "flair", "dwi", "adc", "cbv"]}


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--cbv-table", help="Override paths.cbv_feature_table.")
    args = parser.parse_args()
    settings = settings_from_args(args)
    train_and_explain(settings, "cbv", CBV_CONFIGURATIONS,
                      table_path=args.cbv_table or settings["paths"]["cbv_feature_table"])


if __name__ == "__main__":
    main()
