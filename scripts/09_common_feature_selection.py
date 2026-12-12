"""The three main configurations with one common feature-selection parameter set (q, cap, m, k):
first the set chosen for ADC+DSC, then the set chosen for all five sequences, both read from
outputs/main/summary.json. Outputs: outputs/common_fs_adcdsc_set/, outputs/common_fs_all5_set/.

    python scripts/09_common_feature_selection.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
from radiomics_input_scope.config import add_common_arguments, load_json, settings_from_args
from radiomics_input_scope.runs import train_and_explain


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    main_summary = load_json(Path(settings["paths"]["output_dir"]) / "main" / "summary.json")
    for source, run_name in (("ADC+DSC", "common_fs_adcdsc_set"), ("All5", "common_fs_all5_set")):
        p = main_summary["configs"][source]["fs_params"]
        print(f"{run_name}: q={p['q']} cap={p['cap']} m={p['m']} k={p['k']}", flush=True)
        train_and_explain(settings, run_name, settings["configurations"],
                          fixed_fs_params=(p["q"], p["cap"], p["m"], p["k"]))


if __name__ == "__main__":
    main()
