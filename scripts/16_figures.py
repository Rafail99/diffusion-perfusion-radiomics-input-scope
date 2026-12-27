"""Figures 2, 4, 5 and 6 of the article from saved outputs of the main models, the locked analyses and the tables.

- Figure 2: ROC, calibration and decision curves of the held-out patients.
- Figures 4-5: misclassified held-out ADC+DSC patients at the sensitivity-prioritized threshold
  (treatment-related change called tumor-positive, and the reverse); needs the image manifest.
- Figure 6: SHAP feature importance and sequence shares.

    python scripts/16_figures.py --image-manifest data/manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd

from radiomics_input_scope import figures as FIG
from radiomics_input_scope.config import add_common_arguments, load_json, save_json, settings_from_args


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    root = Path(settings["paths"]["output_dir"])
    figure_dir = Path(settings["paths"]["figure_dir"])
    run_dir = root / "main"
    configurations = settings["configurations"]

    locked = load_json(root / "locked_analyses" / "locked_analyses.json")
    dca = pd.read_csv(root / "locked_analyses" / "dca_patient_level.csv")
    FIG.roc_calibration_dca(run_dir, locked, dca, list(configurations), figure_dir, settings["seed"],
                            settings["bootstrap"]["n"])
    FIG.shap_panels(run_dir, configurations, figure_dir)

    errors = pd.read_csv(root / "tables" / "misclassified_heldout_ADC_DSC.csv")
    errors = errors[errors.threshold_rule == "sens_prioritized"].sort_values("patient_prob", ascending=False)
    manifest = pd.read_csv(settings["paths"]["image_manifest"]).set_index("case_id")
    threshold = errors.threshold.iloc[0] if len(errors) else np.nan
    FIG.misclassified_panel(errors[errors.error == "FP"], manifest, figure_dir, "Figure4_misclassified_TRC_as_TP",
                            "Held-out TRC patients classified as tumor-positive by ADC + DSC "
                            f"(sensitivity-prioritized threshold {threshold:.3f})")
    FIG.misclassified_panel(errors[errors.error == "FN"], manifest, figure_dir, "Figure5_misclassified_TP_as_TRC",
                            f"Held-out tumor-positive patients classified as TRC by ADC + DSC (threshold {threshold:.3f})")
    save_json({"figures": sorted(p.name for p in figure_dir.glob("*.png")), "misclassified_threshold": float(threshold)},
              figure_dir / "figures_manifest.json")
    print("figures written to", figure_dir)


if __name__ == "__main__":
    main()
