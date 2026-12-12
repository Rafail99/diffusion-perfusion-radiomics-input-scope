"""Single-sequence and structural ablations: DSC, ADC, DWI, T1CE and T1CE+FLAIR, with the same pipeline
as the main analysis. Output: outputs/ablations/.

    python scripts/08_ablations.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse

import radiomics_input_scope  # noqa: F401  (thread limits)
from radiomics_input_scope.config import add_common_arguments, settings_from_args
from radiomics_input_scope.runs import train_and_explain

ABLATIONS = {"DSC": ["dsc"], "ADC": ["adc"], "DWI": ["dwi"], "T1CE": ["t1ce"], "T1CE+FLAIR": ["t1ce", "flair"]}


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    train_and_explain(settings_from_args(args), "ablations", ABLATIONS)


if __name__ == "__main__":
    main()
