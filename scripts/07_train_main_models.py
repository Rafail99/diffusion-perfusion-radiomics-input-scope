"""Main analysis: ADC+DSC, DWI+ADC+DSC and all five sequences (feature selection, 17 families x Optuna,
winner, single held-out evaluation, SHAP sequence shares). Output: outputs/main/.

    python scripts/07_train_main_models.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse

import radiomics_input_scope  # noqa: F401  (thread limits)
from radiomics_input_scope.config import add_common_arguments, settings_from_args
from radiomics_input_scope.runs import train_and_explain


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    train_and_explain(settings, "main", settings["configurations"])


if __name__ == "__main__":
    main()
