"""Analysis settings: defaults, YAML loading and command-line overrides."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "paths": {
        "feature_table": "data/features.csv",
        "clinical_table": "data/clinical.csv",
        "image_manifest": "data/manifest.csv",
        "physiologic_values": "outputs/physiologic_values/physiologic_values_per_exam.csv",
        "cbv_feature_table": "outputs/cbv/features_cbv_replaces_dsc.csv",
        "enhancing_feature_table": "outputs/enhancing/features_enhancing.csv",
        "output_dir": "outputs",
        "figure_dir": "figures",
    },
    "seed": 42,
    "n_jobs": None,
    "split": {"test_size": 0.30, "expected_counts": None},
    "features_per_sequence": 1223,
    "configurations": {
        "ADC+DSC": ["adc", "dsc"],
        "DWI+ADC+DSC": ["dwi", "adc", "dsc"],
        "All5": ["t1ce", "flair", "dwi", "adc", "dsc"],
    },
    "cv_folds": 5,
    "feature_selection": {
        "q_grid": [0.05, 0.10, 0.25],
        "cap_grid": [25, 50, 100],
        "m_grid": [15, 30, 50],
        "k_grid": [5, 10, 15, 20],
        "grid_metric": "exam_oof_auc",
        "permutation_trees": 300,
        "permutation_repeats": 20,
    },
    "optuna_trials": 100,
    "bootstrap": {"n": 2000, "n_paired": 5000},
    "clinical_columns": {},
}


def _merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """Default settings updated with the YAML file at `path` (if given)."""
    settings = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path) as handle:
            settings = _merge(settings, yaml.safe_load(handle) or {})
    return settings


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Arguments shared by every analysis script."""
    parser.add_argument("--config", default="config/analysis.yaml", help="YAML settings file.")
    parser.add_argument("--feature-table", help="Override paths.feature_table.")
    parser.add_argument("--clinical-table", help="Override paths.clinical_table.")
    parser.add_argument("--image-manifest", help="Override paths.image_manifest.")
    parser.add_argument("--output-dir", help="Override paths.output_dir.")
    parser.add_argument("--figure-dir", help="Override paths.figure_dir.")
    parser.add_argument("--n-jobs", type=int, help="Parallel workers (default: CPU count - 2).")
    return parser


def settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Load the settings file and apply command-line overrides."""
    settings = load_settings(args.config if args.config and Path(args.config).exists() else None)
    for key in ("feature_table", "clinical_table", "image_manifest", "output_dir", "figure_dir"):
        value = getattr(args, key, None)
        if value:
            settings["paths"][key] = value
    if getattr(args, "n_jobs", None):
        settings["n_jobs"] = args.n_jobs
    return settings


def n_jobs(settings: dict[str, Any]) -> int:
    return settings["n_jobs"] or max(1, (os.cpu_count() or 4) - 2)


def output_dir(settings: dict[str, Any], *parts: str) -> Path:
    path = Path(settings["paths"]["output_dir"]).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(obj, handle, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path: str | Path) -> Any:
    with open(path) as handle:
        return json.load(handle)
