"""Analyses of the locked main models (no retraining of the radiomic models).

Held-out AUCs with CIs, paired comparisons (patient-resampled bootstrap, Holm), calibration with CIs and
Brier skill, operating points from development thresholds, decision curves, development-vs-held-out AUC
across all 51 configuration-family combinations, the simple physiologic benchmark, clinical models,
first exam per patient, and the subgroup without IDH-mutant patients or recent bevacizumab.
Patient-level probability = maximum over the patient's exams. Output: outputs/locked_analyses/.

    python scripts/14_locked_analyses.py --feature-table data/features.csv --clinical-table data/clinical.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from radiomics_input_scope import data as D
from radiomics_input_scope import evaluation as E
from radiomics_input_scope.config import add_common_arguments, load_json, output_dir, save_json, settings_from_args

PHYSIOLOGIC_FEATURES = ["mean_cbf", "mean_adc", "min_adc_p5", "lesion_volume_ml"]
DCA_THRESHOLDS = np.round(np.arange(0.30, 0.8001, 0.01), 2)
PAIRS = [("ADC+DSC", "DWI+ADC+DSC"), ("ADC+DSC", "All5"), ("DWI+ADC+DSC", "All5")]


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--physiologic-values", help="Override paths.physiologic_values.")
    args = parser.parse_args()
    settings = settings_from_args(args)
    warnings.filterwarnings("ignore")
    seed = settings["seed"]
    n_boot, n_paired = settings["bootstrap"]["n"], settings["bootstrap"]["n_paired"]
    columns = settings["clinical_columns"]
    out = output_dir(settings, "locked_analyses")
    run_dir = Path(settings["paths"]["output_dir"]) / "main"
    main_summary = load_json(run_dir / "summary.json")
    configs = list(settings["configurations"])
    winner = {c: main_summary["configs"][c]["winner"]["family"] for c in configs}
    auc_ci = lambda df, level: E.auc_with_ci(df, level, n_boot, seed)
    results: dict = {}

    table = D.load_feature_table(settings["paths"]["feature_table"])
    dev, test = D.locked_split(table, settings)
    clinical = pd.read_csv(settings["paths"]["clinical_table"]).rename(columns={columns["case_id"]: "case_id"})
    numeric = lambda s: pd.to_numeric(s, errors="coerce")
    oof = {c: pd.read_csv(run_dir / c / "predictions" / f"{winner[c]}_oof_exam.csv") for c in configs}
    held = {c: pd.read_csv(run_dir / c / "predictions" / f"{winner[c]}_heldout_exam.csv") for c in configs}

    # Held-out discrimination and paired comparisons.
    results["heldout_auc"] = {c: {"patient": auc_ci(held[c], "patient"), "exam": auc_ci(held[c], "exam")}
                              for c in configs}
    comparisons = {}
    for level in ("patient", "exam"):
        r = {f"{a} - {b}": E.paired_delta(held[a], held[b], level, n_paired, seed) for a, b in PAIRS}
        adjusted = multipletests([v["p_two_sided"] for v in r.values()], method="holm")[1]
        for v, p in zip(r.values(), adjusted):
            v["p_holm"] = float(p)
        comparisons[level] = r
    results["paired_comparisons"] = comparisons | {
        "note": "patient-resampled paired bootstrap; p = 2 x smaller tail of the AUC-difference distribution; "
                "Holm over the 3 pairs within each level"}

    # Calibration (uncalibrated and Platt-recalibrated on development out-of-fold predictions).
    prevalence = float(E.patient_level(oof[configs[0]]).y.mean())
    calibration: dict = {"dev_patient_prevalence": prevalence,
                         "o_e_note": "O:E = sum(observed) / sum(predicted); > 1 means risk underestimated",
                         "platt_note": "logistic regression of the development out-of-fold patient outcome on "
                                       "logit(patient probability), applied to the held-out patient probabilities"}
    for c in configs:
        g, go = E.patient_level(held[c]), E.patient_level(oof[c])
        platt = LogisticRegression(C=np.inf, max_iter=10000).fit(E.logit(go.prob.values).reshape(-1, 1), go.y.values)
        p_platt = platt.predict_proba(E.logit(g.prob.values).reshape(-1, 1))[:, 1]
        calibration[c] = {"uncalibrated": E.calibration_with_ci(g.y.values, g.prob.values, prevalence, n_boot, seed),
                          "platt": E.calibration_with_ci(g.y.values, p_platt, prevalence, n_boot, seed),
                          "platt_coef": [float(platt.intercept_[0]), float(platt.coef_[0, 0])]}
        pd.DataFrame({"patient_id": g.index, "y": g.y.values, "prob": g.prob.values, "prob_platt": p_platt}) \
          .to_csv(out / f"calibration_patient_predictions_{c}.csv", index=False)
    results["calibration"] = calibration

    # Operating points from development thresholds.
    operating = {"rule": "thresholds from development out-of-fold predictions only; Youden = argmax(sensitivity + "
                         "specificity - 1); sensitivity-prioritized = highest threshold with development sensitivity "
                         ">= 0.85; positive if probability >= threshold"}
    for c in configs:
        go = E.patient_level(oof[c])
        youden_p, sensitive_p = E.development_thresholds(go.y.values, go.prob.values)
        youden_e, sensitive_e = E.development_thresholds(oof[c].y.values, oof[c].prob.values)
        g = E.patient_level(held[c])
        operating[c] = {
            "thresholds_patient_level": {"youden": youden_p, "sens_prioritized": sensitive_p},
            "thresholds_exam_level": {"youden": youden_e, "sens_prioritized": sensitive_e},
            "patient": {"youden": E.operating_point_patient(g, youden_p, n_boot, seed),
                        "sens_prioritized": E.operating_point_patient(g, sensitive_p, n_boot, seed)},
            "exam_with_patient_thresholds": {"youden": E.operating_point_exam(held[c], youden_p, n_boot, seed),
                                             "sens_prioritized": E.operating_point_exam(held[c], sensitive_p, n_boot, seed)},
            "exam_with_exam_thresholds": {"youden": E.operating_point_exam(held[c], youden_e, n_boot, seed),
                                          "sens_prioritized": E.operating_point_exam(held[c], sensitive_e, n_boot, seed)}}
    results["operating_points"] = operating

    # Decision curves (patient level).
    dca_rows, dca_summary = [], {}
    for c in configs:
        g = E.patient_level(held[c])
        y, p = g.y.values, g.prob.values
        prevalence_heldout = y.mean()
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            boot.append([E.net_benefit(y[i], p[i], t) for t in DCA_THRESHOLDS])
        boot = np.array(boot)
        favorable = 0
        for j, t in enumerate(DCA_THRESHOLDS):
            nb = E.net_benefit(y, p, t)
            treat_all = prevalence_heldout - (1 - prevalence_heldout) * t / (1 - t)
            favorable += int(nb > max(treat_all, 0))
            dca_rows.append(dict(config=c, threshold=t, net_benefit=nb, nb_ci_lo=np.percentile(boot[:, j], 2.5),
                                 nb_ci_hi=np.percentile(boot[:, j], 97.5), treat_all=treat_all, treat_none=0.0,
                                 model_beats_both=nb > max(treat_all, 0)))
        first = next((float(t) for t in DCA_THRESHOLDS if E.net_benefit(y, p, t) >
                      max(prevalence_heldout - (1 - prevalence_heldout) * t / (1 - t), 0)), None)
        dca_summary[c] = dict(n_thresholds=len(DCA_THRESHOLDS), n_favorable=favorable, lowest_favorable_threshold=first)
    pd.DataFrame(dca_rows).to_csv(out / "dca_patient_level.csv", index=False)
    results["decision_curves"] = dca_summary | {"thresholds": "0.30-0.80 step 0.01 (51)",
                                                "bands": "patient bootstrap, percentile"}

    # Development (out-of-fold) versus held-out AUC across all configuration-family combinations.
    rows = [dict(config=c, family=f, **{k: v[k] for k in ("oof_patient_auc", "heldout_patient_auc", "oof_exam_auc",
                                                           "heldout_exam_auc")})
            for c in configs for f, v in main_summary["configs"][c]["families"].items()]
    combos = pd.DataFrame(rows)
    combos.to_csv(out / "cv_vs_heldout.csv", index=False)
    r1, p1 = spearmanr(combos.oof_patient_auc, combos.heldout_patient_auc)
    r2, p2 = spearmanr(combos.oof_exam_auc, combos.heldout_exam_auc)
    results["cv_vs_heldout"] = dict(n_combinations=len(combos), spearman_patient=dict(rho=float(r1), p=float(p1)),
                                    spearman_exam=dict(rho=float(r2), p=float(p2)))

    # Simple physiologic benchmark: standardized logistic regression on four raw values, C tuned on the main folds.
    raw = pd.read_csv(args.physiologic_values or settings["paths"]["physiologic_values"])
    folds = pd.read_csv(run_dir / "cv_folds.csv")
    dv = dev[["case_id", "patient_id", "y"]].merge(raw, on="case_id").merge(folds[["case_id", "fold"]], on="case_id")
    te = test[["case_id", "patient_id", "y"]].merge(raw, on="case_id")
    c_grid = np.logspace(-3, 3, 13)
    lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10000))
    cv_auc = []
    for C in c_grid:
        p = np.zeros(len(dv))
        for f in range(settings["cv_folds"]):
            train, validation = dv.fold != f, dv.fold == f
            p[validation.values] = lr(C).fit(dv.loc[train, PHYSIOLOGIC_FEATURES], dv.y[train]) \
                                        .predict_proba(dv.loc[validation, PHYSIOLOGIC_FEATURES])[:, 1]
        g = E.patient_level(dv.assign(prob=p))
        cv_auc.append(roc_auc_score(g.y, g.prob))
    best_c = float(c_grid[int(np.argmax(cv_auc))])
    model = lr(best_c).fit(dv[PHYSIOLOGIC_FEATURES], dv.y)
    physiologic = te[["case_id", "patient_id", "y"]].assign(prob=model.predict_proba(te[PHYSIOLOGIC_FEATURES])[:, 1])
    physiologic.to_csv(out / "physiologic_benchmark_heldout_exam.csv", index=False)
    results["physiologic_benchmark"] = dict(
        features=PHYSIOLOGIC_FEATURES, C_grid=c_grid.tolist(),
        inner_cv_patient_auc=dict(zip([f"{c:g}" for c in c_grid], map(float, cv_auc))), C_chosen=best_c,
        coefficients_standardized=dict(zip(PHYSIOLOGIC_FEATURES, model[-1].coef_[0].tolist())),
        heldout_patient=auc_ci(physiologic, "patient"), heldout_exam=auc_ci(physiologic, "exam"),
        delta_vs_ADC_DSC_patient=E.paired_delta(held["ADC+DSC"], physiologic, "patient", n_paired, seed),
        delta_vs_ADC_DSC_exam=E.paired_delta(held["ADC+DSC"], physiologic, "exam", n_paired, seed),
        inner_cv="main-run development folds; C chosen by patient-level out-of-fold AUC",
        group_medians_dev_exam={k: {"TP": float(dv.loc[dv.y == 1, k].median()),
                                    "TRC": float(dv.loc[dv.y == 0, k].median())} for k in PHYSIOLOGIC_FEATURES})

    # Clinical models: age; age + MGMT (patients with known, concordant MGMT); ADC+DSC radiomic score + age.
    by_case = clinical.set_index("case_id")
    age = numeric(by_case[columns["age"]])
    mgmt_values = clinical.groupby("patient_id")[columns["mgmt"]].agg(lambda s: s.dropna().unique().tolist())
    mgmt = mgmt_values.map(lambda v: "missing" if len(v) == 0 else ("discordant" if len(v) > 1 else v[0]))

    def fit_eval(select, dvx, tex, name):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=10000)).fit(select(dvx), dvx.y)
        pred = tex[["case_id", "patient_id", "y"]].assign(prob=model.predict_proba(select(tex))[:, 1])
        pred.to_csv(out / f"clinical_{name}_heldout_exam.csv", index=False)
        return dict(heldout_patient=auc_ci(pred, "patient"), heldout_exam=auc_ci(pred, "exam"),
                    n_dev_exams=int(len(dvx)), n_dev_patients=int(dvx.patient_id.nunique()),
                    coef_standardized=model[-1].coef_[0].tolist(), intercept=float(model[-1].intercept_[0]))

    dvc = dev[["case_id", "patient_id", "y"]].assign(age=age.loc[dev.case_id].values)
    tec = test[["case_id", "patient_id", "y"]].assign(age=age.loc[test.case_id].values)
    clin = {"age_only": fit_eval(lambda x: x[["age"]], dvc, tec, "age_only")}
    known = mgmt[mgmt.isin(["Methylated", "Unmethylated"])]
    methylated = lambda x: (x.patient_id.map(known) == "Methylated").astype(int)
    dvm = dvc[dvc.patient_id.isin(known.index)].assign(mgmt=methylated)
    tem = tec[tec.patient_id.isin(known.index)].assign(mgmt=methylated)
    clin["age_mgmt"] = fit_eval(lambda x: x[["age", "mgmt"]], dvm, tem, "age_mgmt")
    subset = held["ADC+DSC"][held["ADC+DSC"].patient_id.isin(known.index)]
    clin["age_mgmt"]["ADC_DSC_on_same_heldout_subset"] = {"patient": auc_ci(subset, "patient"),
                                                          "exam": auc_ci(subset, "exam")}
    dvr = dvc.merge(oof["ADC+DSC"][["case_id", "prob"]], on="case_id").assign(lg=lambda x: E.logit(x.prob.values))
    ter = tec.merge(held["ADC+DSC"][["case_id", "prob"]], on="case_id").assign(lg=lambda x: E.logit(x.prob.values))
    clin["combined_radiomic_age"] = fit_eval(lambda x: x[["lg", "age"]], dvr, ter, "combined_radiomic_age")
    clin["combined_radiomic_age"]["inputs"] = ("logit(ADC+DSC development out-of-fold exam probability) and age; "
                                               "applied to logit(ADC+DSC held-out probability) and age")
    clin["mgmt_status_counts_patients"] = mgmt.value_counts().to_dict()
    clin["mgmt_status_counts_by_set"] = {s: mgmt.loc[x.patient_id.unique()].value_counts().to_dict()
                                         for s, x in (("dev", dev), ("heldout", test))}
    results["clinical_models"] = clin

    # First exam per held-out patient, and patients whose exams carry both labels.
    days = numeric(by_case[columns["days_from_initial_treatment"]])
    order = test[["case_id", "patient_id"]].assign(days=days.loc[test.case_id].values,
                                                   suffix=test.case_id.str.rsplit("_", n=1).str[1].astype(int))
    order["order_key"] = order.days.fillna(np.inf) * -1
    first = order.sort_values(["patient_id", "order_key", "suffix"]).groupby("patient_id").head(1)
    agrees = int((first.suffix == order.groupby("patient_id").suffix.min().loc[first.patient_id].values).sum())
    first_exam = {"rule": "earliest = least time since initial surgery, treatment or diagnosis; ties or unknown -> "
                          "lowest exam suffix", "n_patients": int(len(first)), "agrees_with_lowest_suffix": agrees}
    for c in configs:
        first_exam[c] = auc_ci(held[c][held[c].case_id.isin(first.case_id)], "exam")
    first.to_csv(out / "first_exam_per_heldout_patient.csv", index=False)
    discordant = {}
    for name, part in (("whole_cohort", table), ("dev", dev), ("heldout", test)):
        g = part.assign(sfx=part.case_id.str.rsplit("_", n=1).str[1].astype(int)) \
                .sort_values(["patient_id", "sfx"]).groupby("patient_id")
        both = g.y.agg(lambda s: s.nunique() > 1)
        sequences = g.y.agg(lambda s: "-".join("TP" if v else "TRC" for v in s))
        discordant[name] = dict(n_patients_both_labels=int(both.sum()), n_multi_exam_patients=int((g.size() > 1).sum()),
                                label_sequences=sequences[both].value_counts().to_dict(),
                                patients=sorted(both[both].index.tolist()))
    results["first_exam"] = first_exam
    results["discordant_labels"] = discordant | {"note": "labels in exam-suffix (chronological) order"}

    # Subgroup without IDH-mutant patients and without exams within 28 days of bevacizumab.
    bevacizumab_28d = numeric(by_case[columns["bevacizumab_days"]]).between(-28, 0)
    idh_mutant = set(clinical.loc[clinical[columns["idh"]] == "Mutant", "patient_id"])
    keep = lambda df: df[~df.patient_id.isin(idh_mutant) & ~df.case_id.map(bevacizumab_28d).fillna(False).astype(bool)]
    subgroup = {"rule": "drop all exams of patients with any IDH-mutant exam; drop exams with the last bevacizumab "
                        "dose 0-28 days before acquisition",
                "n_exams_bev28_whole_cohort": int(bevacizumab_28d.sum()),
                "n_idh_mutant_patients_whole_cohort": len(idh_mutant)}
    for c in configs:
        h = keep(held[c])
        subgroup[c] = {"patient": auc_ci(h, "patient"), "exam": auc_ci(h, "exam")}
    results["subgroup"] = subgroup

    save_json(results, out / "locked_analyses.json")
    for c in configs:
        a = results["heldout_auc"][c]["patient"]
        print(f"{c}: held-out patient AUC {a['auc']:.3f} ({a['ci95'][0]:.3f}-{a['ci95'][1]:.3f})")


if __name__ == "__main__":
    main()
