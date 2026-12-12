"""Model development and the single held-out evaluation for one or more input configurations.

Steps per configuration (development data only until step 6):
  1. 5-fold StratifiedGroupKFold (shuffled) on development exams, groups = patient.
  2. Feature-selection grid (q x cap x m x k = 108), per-fold selections cached, each combination scored
     by L2 logistic regression (C = 1, standardized) on exam-level out-of-fold AUC; ties -> smaller k, m,
     q, cap. Alternatively a fixed parameter set.
  3. Feature selection refitted on the whole development set with the chosen parameters.
  4. 17 families x Optuna TPE x N trials on the cached per-fold selections; objective = patient-level
     out-of-fold AUC (patient probability = maximum over the patient's exams).
  5. Winner = highest patient-level out-of-fold AUC (ties -> exam-level AUC, then family order).
  6. Every tuned family refitted on the development set and applied once to the held-out set.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as D
from . import feature_selection as FS
from . import models as M
from .config import n_jobs, save_json
from .evaluation import bootstrap_auc_ci, patient_auc


def oof_predict(build: Callable, X: np.ndarray, y: np.ndarray, fold: np.ndarray,
                features_per_fold: list[np.ndarray]) -> np.ndarray:
    """Out-of-fold probabilities; each fold uses the features selected on its own training part."""
    p = np.full(len(y), np.nan)
    for f in range(int(fold.max()) + 1):
        train, validation = fold != f, fold == f
        features = features_per_fold[f]
        model = build().fit(X[np.ix_(train, features)], y[train])
        p[validation] = model.predict_proba(X[np.ix_(validation, features)])[:, 1]
    return p


def stage_task(X, y, groups, sequence_of, fold, f, q, cap, m_values, seed, fs_settings):
    train = fold != f
    return (f, q, cap), FS.stage_selection(X[train], y[train], groups[train], sequence_of, q, cap,
                                           m_values, seed, fs_settings)


def _grid_scorer():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=10000))


def score_grid(X, y, patient_ids, fold, cache, grid, n_folds, metric):
    """Score every (q, cap, m, k) combination; return the table and the chosen combination."""
    rows = []
    for q in grid["q"]:
        for cap in grid["cap"]:
            for m in grid["m"]:
                for k in grid["k"]:
                    per_fold = [np.array(cache[(f, q, cap)]["by_m"][m]["ranked"][:k], int) for f in range(n_folds)]
                    p = oof_predict(_grid_scorer, X, y, fold, per_fold)
                    ids = pd.DataFrame({"patient_id": patient_ids, "y": y, "prob": p})
                    rows.append(dict(q=q, cap=cap, m=m, k=k, patient_oof_auc=patient_auc(ids),
                                     exam_oof_auc=roc_auc_score(y, p),
                                     min_feats_in_fold=int(min(len(x) for x in per_fold)),
                                     any_fdr_fallback=any(cache[(f, q, cap)]["fdr_fallback"] for f in range(n_folds))))
    table = pd.DataFrame(rows)
    best = table.sort_values([metric, "k", "m", "q", "cap"], ascending=[False, True, True, True, True]).iloc[0]
    return table, best


def run_study(family: str, X, y, patient_ids, fold, features_per_fold, n_trials: int, seed: int,
              trials_path: Path | None = None) -> dict[str, Any]:
    """Optuna TPE search for one family; objective = patient-level out-of-fold AUC (failures score 0)."""
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ids = pd.DataFrame({"patient_id": patient_ids, "y": y})

    def objective(trial):
        params = M.suggest(family, trial)
        try:
            p = oof_predict(lambda: M.build(family, params, seed), X, y, fold, features_per_fold)
            if not np.all(np.isfinite(p)):
                raise ValueError("non-finite probabilities")
            ids["prob"] = p
            trial.set_user_attr("exam_auc", float(roc_auc_score(y, p)))
            return float(patient_auc(ids))
        except Exception as error:
            trial.set_user_attr("error", repr(error)[:300])
            return 0.0

    start = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    trials = study.trials_dataframe()
    if trials_path is not None:
        trials.to_csv(trials_path, index=False)
    best = study.best_trial
    return dict(family=family, best_value=best.value, best_trial=best.number,
                params=M.suggest(family, optuna.trial.FixedTrial(best.params)),
                exam_auc=best.user_attrs.get("exam_auc"), n_failed=int((trials["value"] == 0.0).sum()),
                seconds=time.time() - start)


def train_configurations(table: pd.DataFrame, reference: pd.DataFrame, configurations: dict[str, list[str]],
                         out_dir: str | Path, settings: dict[str, Any], pipeline_seed: int | None = None,
                         fixed_fs_params: tuple[float, int, int, int] | None = None) -> dict[str, Any]:
    """Run the full development pipeline and the single held-out evaluation; write all outputs to `out_dir`.

    `reference` is the full-cohort feature table that defines the patient split. `pipeline_seed` controls
    the CV folds, the inner hold-out, the permutation-importance forest, Optuna and the estimators; the
    split and the bootstrap always use `settings["seed"]`.
    """
    warnings.filterwarnings("ignore")
    seed = settings["seed"]
    pipeline_seed = seed if pipeline_seed is None else pipeline_seed
    workers = n_jobs(settings)
    n_folds = settings["cv_folds"]
    fs_settings = settings["feature_selection"]
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    dev, test = D.split_like(table, reference, settings)
    fold = D.cv_folds(dev, n_folds, pipeline_seed)
    y, pid = dev.y.values, dev.patient_id.values
    pd.DataFrame({"case_id": dev.case_id, "patient_id": pid, "y": y, "fold": fold}).to_csv(base / "cv_folds.csv",
                                                                                         index=False)
    inputs = {}
    for name, sequences in configurations.items():
        cols = D.feature_columns(table, sequences, settings["features_per_sequence"])
        inputs[name] = dict(cols=cols, X=dev[cols].to_numpy(float), Xt=test[cols].to_numpy(float),
                            seq=np.array([c.split("__")[0] for c in cols]))
        (base / name / "optuna_trials").mkdir(parents=True, exist_ok=True)

    if fixed_fs_params:
        grid = dict(q=[fixed_fs_params[0]], cap=[fixed_fs_params[1]], m=[fixed_fs_params[2]], k=[fixed_fs_params[3]])
    else:
        grid = dict(q=fs_settings["q_grid"], cap=fs_settings["cap_grid"], m=fs_settings["m_grid"],
                    k=fs_settings["k_grid"])

    # Per-fold selections for every (q, cap); mRMR breadth and k are prefixes.
    tasks = [(name, f, q, cap) for name in inputs for f in range(n_folds) for q in grid["q"] for cap in grid["cap"]]
    results = Parallel(n_jobs=workers)(
        delayed(stage_task)(inputs[name]["X"], y, pid, inputs[name]["seq"], fold, f, q, cap, tuple(grid["m"]),
                            pipeline_seed, fs_settings) for name, f, q, cap in tasks)
    cache: dict[str, dict] = {name: {} for name in inputs}
    for (name, *_), (key, stages) in zip(tasks, results):
        cache[name][key] = stages

    chosen = {}
    for name, inp in inputs.items():
        save_json({f"fold{f}|q={q}|cap={cap}": st for (f, q, cap), st in cache[name].items()}
                  | {"feature_names": inp["cols"]}, base / name / "fs_cache_per_fold.json")
        grid_table, best = score_grid(inp["X"], y, pid, fold, cache[name], grid, n_folds, fs_settings["grid_metric"])
        grid_table.to_csv(base / name / "fs_grid.csv", index=False)
        chosen[name] = dict(q=float(best.q), cap=int(best.cap), m=int(best.m), k=int(best.k),
                            fs_grid_patient_oof_auc=float(best.patient_oof_auc),
                            selected_by="fixed parameters" if fixed_fs_params else "development grid search")

    finals = Parallel(n_jobs=workers)(
        delayed(FS.select_final)(inputs[n]["X"], y, pid, inputs[n]["seq"], chosen[n]["q"], chosen[n]["cap"],
                                 chosen[n]["m"], chosen[n]["k"], pipeline_seed, fs_settings) for n in inputs)
    final_features = {}
    for name, (selected, stages) in zip(inputs, finals):
        cols = inputs[name]["cols"]
        final_features[name] = selected
        names = [cols[i] for i in selected]
        record = {k: v for k, v in stages.items() if k != "by_m"}
        by_m = stages["by_m"][chosen[name]["m"]]
        record.update(mrmr_selected=[cols[i] for i in by_m["mrmr"]], perm_ranked=[cols[i] for i in by_m["ranked"]],
                      perm_importance=by_m["importance"])
        save_json(dict(params=chosen[name], final_features=names, stages=record), base / name / "final_feature_selection.json")

    per_fold = {n: [np.array(cache[n][(f, chosen[n]["q"], chosen[n]["cap"])]["by_m"][chosen[n]["m"]]["ranked"]
                             [:chosen[n]["k"]], int) for f in range(n_folds)] for n in inputs}
    jobs = [(name, family) for name in inputs for family in M.FAMILIES]
    studies = Parallel(n_jobs=workers)(
        delayed(run_study)(family, inputs[name]["X"], y, pid, fold, per_fold[name], settings["optuna_trials"],
                           pipeline_seed, base / name / "optuna_trials" / f"{family}.csv") for name, family in jobs)

    def finalize(name, study):
        warnings.filterwarnings("ignore")
        inp = inputs[name]
        build = lambda: M.build(study["family"], study["params"], pipeline_seed)
        p = oof_predict(build, inp["X"], y, fold, per_fold[name])
        features = final_features[name]
        p_test = build().fit(inp["X"][:, features], y).predict_proba(inp["Xt"][:, features])[:, 1]
        return p, p_test

    predictions = Parallel(n_jobs=workers)(delayed(finalize)(name, s) for (name, _), s in zip(jobs, studies))

    summary = {name: {"fs_params": chosen[name], "families": {}} for name in inputs}
    for (name, family), study, (p, p_test) in zip(jobs, studies, predictions):
        oof = pd.DataFrame({"case_id": dev.case_id.values, "patient_id": pid, "y": y, "fold": fold, "prob": p})
        held = pd.DataFrame({"case_id": test.case_id.values, "patient_id": test.patient_id.values,
                             "y": test.y.values, "prob": p_test})
        pred_dir = base / name / "predictions"
        pred_dir.mkdir(exist_ok=True)
        for label, frame in (("oof", oof), ("heldout", held)):
            frame.to_csv(pred_dir / f"{family}_{label}_exam.csv", index=False)
            frame.groupby("patient_id").agg(y=("y", "max"), prob=("prob", "max"), n_exams=("y", "size")) \
                 .reset_index().to_csv(pred_dir / f"{family}_{label}_patient.csv", index=False)
        oof_patient = patient_auc(oof)
        if abs(oof_patient - study["best_value"]) > 1e-9:
            raise RuntimeError(f"{name}/{family}: refit OOF AUC differs from the Optuna best value")
        summary[name]["families"][family] = dict(
            oof_patient_auc=oof_patient, oof_exam_auc=float(roc_auc_score(y, p)),
            heldout_patient_auc=patient_auc(held), heldout_exam_auc=float(roc_auc_score(held.y, held.prob)),
            best_params=study["params"], best_trial=study["best_trial"], n_failed_trials=study["n_failed"],
            seconds=study["seconds"])

    n_boot = settings["bootstrap"]["n"]
    for name in inputs:
        families = pd.DataFrame(summary[name]["families"]).T
        families["order"] = [M.FAMILIES.index(f) for f in families.index]
        winner = families.sort_values(["oof_patient_auc", "oof_exam_auc", "order"],
                                      ascending=[False, False, True]).index[0]
        held = pd.read_csv(base / name / "predictions" / f"{winner}_heldout_exam.csv")
        ci_patient, skipped_patient = bootstrap_auc_ci(held, "patient", n_boot, seed)
        ci_exam, skipped_exam = bootstrap_auc_ci(held, "exam", n_boot, seed)
        row = summary[name]["families"][winner]
        summary[name]["winner"] = dict(
            family=winner, **{k: row[k] for k in ("oof_patient_auc", "oof_exam_auc", "heldout_patient_auc",
                                                  "heldout_exam_auc")},
            heldout_patient_auc_ci95=ci_patient, heldout_exam_auc_ci95_patient_clustered=ci_exam,
            bootstrap=dict(n=n_boot, seed=seed, skipped_one_class=[skipped_patient, skipped_exam]),
            final_features=[inputs[name]["cols"][i] for i in final_features[name]])
        families.drop(columns="order").to_csv(base / name / "family_summary.csv")

    result = dict(seed=seed, pipeline_seed=pipeline_seed, trials_per_family=settings["optuna_trials"],
                  class_weighting="none", resampling="none", configs=summary, search_spaces=M.SEARCH_SPACES)
    save_json(result, base / "summary.json")
    return result


def parse_configurations(items: list[str]) -> dict[str, list[str]]:
    """Parse `NAME=seq1,seq2` command-line items."""
    out = {}
    for item in items:
        name, sequences = item.split("=")
        out[name] = sequences.split(",")
    return out
