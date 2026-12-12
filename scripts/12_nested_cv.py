"""Nested cross-validation of each main configuration's winning family (development data only).

Outer loop: the 5 folds of the main run. Inside each outer training set: an inner shuffled 5-fold
StratifiedGroupKFold; the full feature-selection grid (same scoring and tie rule) and the Optuna search of
the winning family are redone on the inner folds only; feature selection is refitted on the outer training
set with the chosen parameters, the tuned model is fitted, and the outer test fold is predicted once.
Reported: pooled outer patient- and exam-level AUC, mean +/- SD of the per-fold patient AUC, and the
non-nested out-of-fold AUC of the main run. Output: outputs/nested_cv/.

    python scripts/12_nested_cv.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from radiomics_input_scope import data as D
from radiomics_input_scope import feature_selection as FS
from radiomics_input_scope import models as M
from radiomics_input_scope.config import add_common_arguments, load_json, n_jobs, save_json, settings_from_args
from radiomics_input_scope.evaluation import patient_auc
from radiomics_input_scope.training import run_study, score_grid, stage_task


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    warnings.filterwarnings("ignore")
    seed, workers, n_folds = settings["seed"], n_jobs(settings), settings["cv_folds"]
    fs_settings = settings["feature_selection"]
    configurations = settings["configurations"]
    out = Path(settings["paths"]["output_dir"]) / "nested_cv"
    main_dir = Path(settings["paths"]["output_dir"]) / "main"
    main_summary = load_json(main_dir / "summary.json")

    table = D.load_feature_table(settings["paths"]["feature_table"])
    dev, _ = D.locked_split(table, settings)
    folds = pd.read_csv(main_dir / "cv_folds.csv")
    if not (folds.case_id.values == dev.case_id.values).all():
        raise ValueError("cv_folds.csv of the main run does not match the development set")
    outer = folds.fold.values
    y, pid = dev.y.values, dev.patient_id.values

    inputs, inner = {}, {}
    for name, sequences in configurations.items():
        cols = D.feature_columns(table, sequences, settings["features_per_sequence"])
        inputs[name] = (cols, dev[cols].to_numpy(float), np.array([c.split("__")[0] for c in cols]))
    for o in range(n_folds):
        train = np.where(outer != o)[0]
        inner[o] = (train, D.cv_folds(dev.iloc[train], n_folds, seed))

    grid = dict(q=fs_settings["q_grid"], cap=fs_settings["cap_grid"], m=fs_settings["m_grid"], k=fs_settings["k_grid"])
    tasks = [(c, o, f, q, cap) for c in configurations for o in range(n_folds) for f in range(n_folds)
             for q in grid["q"] for cap in grid["cap"]]
    results = Parallel(n_jobs=workers)(
        delayed(stage_task)(inputs[c][1][inner[o][0]], y[inner[o][0]], pid[inner[o][0]], inputs[c][2], inner[o][1],
                            f, q, cap, tuple(grid["m"]), seed, fs_settings) for c, o, f, q, cap in tasks)
    cache: dict = {}
    for (c, o, *_), (key, stages) in zip(tasks, results):
        cache.setdefault((c, o), {})[key] = stages

    def choose(c, o):
        train, inner_fold = inner[o]
        _, best = score_grid(inputs[c][1][train], y[train], pid[train], inner_fold, cache[(c, o)], grid, n_folds,
                             fs_settings["grid_metric"])
        return c, o, dict(q=float(best.q), cap=int(best.cap), m=int(best.m), k=int(best.k),
                          grid_metric=fs_settings["grid_metric"], inner_grid_auc=float(best[fs_settings["grid_metric"]]))

    chosen = {(c, o): p for c, o, p in Parallel(n_jobs=workers)(
        delayed(choose)(c, o) for c in configurations for o in range(n_folds))}

    jobs = []
    for c in configurations:
        family = main_summary["configs"][c]["winner"]["family"]
        for o in range(n_folds):
            p = chosen[(c, o)]
            per_fold = [np.array(cache[(c, o)][(f, p["q"], p["cap"])]["by_m"][p["m"]]["ranked"][:p["k"]], int)
                        for f in range(n_folds)]
            trials_dir = out / c / f"outer{o}" / "optuna_trials"
            trials_dir.mkdir(parents=True, exist_ok=True)
            jobs.append((c, o, family, per_fold, trials_dir / f"{family}.csv"))
    studies = Parallel(n_jobs=workers)(
        delayed(run_study)(family, inputs[c][1][inner[o][0]], y[inner[o][0]], pid[inner[o][0]], inner[o][1],
                           per_fold, settings["optuna_trials"], seed, path) for c, o, family, per_fold, path in jobs)

    def outer_fit(c, o, family, params):
        warnings.filterwarnings("ignore")
        train, test = inner[o][0], np.where(outer == o)[0]
        p = chosen[(c, o)]
        selected, _ = FS.select_final(inputs[c][1][train], y[train], pid[train], inputs[c][2], p["q"], p["cap"],
                                      p["m"], p["k"], seed, fs_settings)
        model = M.build(family, params, seed).fit(inputs[c][1][np.ix_(train, selected)], y[train])
        return c, o, test, model.predict_proba(inputs[c][1][np.ix_(test, selected)])[:, 1], \
            [inputs[c][0][i] for i in selected]

    fitted = Parallel(n_jobs=workers)(delayed(outer_fit)(c, o, family, s["params"])
                                      for (c, o, family, _, _), s in zip(jobs, studies))
    summary = {}
    for c in configurations:
        prob = np.full(len(y), np.nan)
        per_fold = []
        for (cc, o, test, p, features), s in zip(fitted, studies):
            if cc != c:
                continue
            prob[test] = p
            frame = pd.DataFrame({"patient_id": pid[test], "y": y[test], "prob": p})
            per_fold.append(dict(outer_fold=o, patient_auc=patient_auc(frame), exam_auc=float(roc_auc_score(y[test], p)),
                                 n_patients=int(frame.patient_id.nunique()),
                                 n_trc_patients=int((frame.groupby("patient_id").y.max() == 0).sum()),
                                 inner_best_auc=s["best_value"], fs_params=chosen[(c, o)], best_params=s["params"],
                                 features=features))
        predictions = pd.DataFrame({"case_id": dev.case_id.values, "patient_id": pid, "y": y, "outer_fold": outer,
                                    "prob": prob})
        predictions.to_csv(out / c / "nested_outer_predictions_exam.csv", index=False)
        fold_auc = np.array([r["patient_auc"] for r in per_fold])
        winner = main_summary["configs"][c]["winner"]
        summary[c] = dict(family=winner["family"], nested_pooled_patient_auc=patient_auc(predictions),
                          nested_pooled_exam_auc=float(roc_auc_score(y, prob)),
                          nested_fold_patient_auc_mean=float(fold_auc.mean()),
                          nested_fold_patient_auc_sd=float(fold_auc.std(ddof=1)),
                          nonnested_oof_patient_auc=winner["oof_patient_auc"],
                          nonnested_oof_exam_auc=winner["oof_exam_auc"], per_outer_fold=per_fold)
    save_json(dict(design="outer = main-run folds; inner shuffled 5-fold StratifiedGroupKFold; feature-selection "
                          "grid and Optuna redone per outer training set; winning family only", configs=summary),
              out / "nested_cv_summary.json")
    print(json.dumps({c: {k: v for k, v in s.items() if k != "per_outer_fold"} for c, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
