"""SHAP sequence shares of each configuration's winning model.

The winner is refitted on the whole development set with its final features and explained on the
development exams with a model-agnostic PermutationExplainer on P(tumor-positive) (masker = development
exams), identical for every family so that shares are comparable. Sequence share = sum over the
sequence's features of mean |SHAP|, divided by the total.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from . import data as D
from . import models as M
from .config import load_json, save_json


def sequence_shares(run_dir: str | Path, table: pd.DataFrame, reference: pd.DataFrame,
                    settings: dict[str, Any]) -> dict[str, Any]:
    """Compute SHAP values for every configuration of a run; write per-feature and per-sequence outputs."""
    warnings.filterwarnings("ignore")
    base = Path(run_dir)
    summary = load_json(base / "summary.json")
    seed = summary["pipeline_seed"]
    dev, _ = D.split_like(table, reference, settings)
    y = dev.y.values
    out = {}
    for name, config in summary["configs"].items():
        winner = config["winner"]["family"]
        features = config["winner"]["final_features"]
        X = dev[features].to_numpy(float)
        model = M.build(winner, config["families"][winner]["best_params"], seed).fit(X, y)
        explainer = shap.PermutationExplainer(lambda Z: model.predict_proba(Z)[:, 1],
                                              shap.maskers.Independent(X, max_samples=X.shape[0]), seed=seed)
        values = explainer(X, max_evals=2 * X.shape[1] * 10 + 1, silent=True).values
        importance = np.abs(values).mean(0)
        sequence = [f.split("__")[0] for f in features]
        share = pd.Series(importance, index=sequence).groupby(level=0).sum()
        share = (share / share.sum()).sort_values(ascending=False)
        pd.DataFrame(values, columns=features, index=dev.case_id).to_csv(base / name / "shap_values_dev.csv")
        pd.DataFrame({"feature": features, "sequence": sequence, "mean_abs_shap": importance}) \
          .sort_values("mean_abs_shap", ascending=False).to_csv(base / name / "shap_feature_importance.csv", index=False)
        out[name] = {"winner": winner, "sequence_share": share.round(4).to_dict()}
    result = {"explainer": f"PermutationExplainer, background = development exams, seed {seed}", "configs": out}
    save_json(result, base / "shap_sequence_shares.json")
    return result
