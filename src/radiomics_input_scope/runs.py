"""Shared entry point for the training scripts: train, explain and print the winners."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import data as D
from .explain import sequence_shares
from .training import train_configurations


def train_and_explain(settings: dict[str, Any], run_name: str, configurations: dict[str, list[str]],
                      table_path: str | None = None, pipeline_seed: int | None = None,
                      fixed_fs_params: tuple[float, int, int, int] | None = None) -> dict[str, Any]:
    """Train the configurations on `table_path` (default: the main feature table) and compute SHAP shares.

    The patient split is always derived from the main feature table.
    """
    reference = D.load_feature_table(settings["paths"]["feature_table"])
    table = reference if table_path is None else D.load_feature_table(table_path)
    run_dir = Path(settings["paths"]["output_dir"]) / run_name
    summary = train_configurations(table, reference, configurations, run_dir, settings, pipeline_seed, fixed_fs_params)
    shares = sequence_shares(run_dir, table, reference, settings)
    for name, config in summary["configs"].items():
        w = config["winner"]
        print(f"{name}: {w['family']}  OOF patient {w['oof_patient_auc']:.3f}  held-out patient "
              f"{w['heldout_patient_auc']:.3f}  held-out exam {w['heldout_exam_auc']:.3f}  "
              f"SHAP {json.dumps(shares['configs'][name]['sequence_share'])}", flush=True)
    return summary
