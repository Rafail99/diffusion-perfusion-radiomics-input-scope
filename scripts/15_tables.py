"""Tables.

- Table 1: development versus held-out patients (age, sex, MGMT including missing and discordant, IDH,
  exams per patient, bevacizumab within 28 days, follow-up).
- Treatment-related-change subtypes (exam and patient level) and follow-up duration.
- Misclassified held-out ADC+DSC patients at both development thresholds, with the radiotherapy-to-MRI interval.
- Supplementary: per-fold feature-selection stage counts at the chosen parameters and at the final fit,
  final feature lists, best hyperparameters and search spaces, for every model run in the output folder.
Output: outputs/tables/.

    python scripts/15_tables.py --feature-table data/features.csv --clinical-table data/clinical.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, ttest_ind

from radiomics_input_scope import data as D
from radiomics_input_scope import models as M
from radiomics_input_scope.config import add_common_arguments, load_json, output_dir, save_json, settings_from_args


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    columns = settings["clinical_columns"]
    root = Path(settings["paths"]["output_dir"])
    out = output_dir(settings, "tables")
    table = D.load_feature_table(settings["paths"]["feature_table"])
    dev, test = D.locked_split(table, settings)

    numeric = lambda s: pd.to_numeric(s, errors="coerce")
    lab = pd.read_csv(settings["paths"]["clinical_table"]).rename(columns={columns["case_id"]: "case_id"})
    lab["age"] = numeric(lab[columns["age"]])
    lab["fu_days"] = numeric(lab[columns["follow_up_days"]])
    lab["last_rt_days"] = numeric(lab[columns["last_radiation_days"]])
    lab["bev28"] = numeric(lab[columns["bevacizumab_days"]]).between(-28, 0)
    lab["sfx"] = lab.case_id.str.rsplit("_", n=1).str[1].astype(int)
    lab["set"] = np.where(lab.patient_id.isin(dev.patient_id), "dev", "heldout")
    lab["y"] = (lab.initial_class == D.POSITIVE_CLASS).astype(int)

    # Patient-level descriptors (first exam = lowest suffix, chronological).
    first = lab.sort_values("sfx").groupby("patient_id").head(1).set_index("patient_id")
    P = pd.DataFrame(index=first.index)
    P["set"] = first.set
    P["tp"] = lab.groupby("patient_id").y.max()
    P["age_first_exam"] = first.age
    P["sex"] = first[columns["sex"]]
    P["n_exams"] = lab.groupby("patient_id").size()
    status = lambda v: "missing" if not v else ("discordant" if len(v) > 1 else v[0])
    P["mgmt"] = lab.groupby("patient_id")[columns["mgmt"]].agg(lambda s: s.dropna().unique().tolist()).map(status)
    P["idh"] = lab.groupby("patient_id")[columns["idh"]].agg(lambda s: s.dropna().unique().tolist()).map(status)
    P["any_bev28"] = lab.groupby("patient_id").bev28.any()
    P["fu_from_first_exam_days"] = first.fu_days
    in_dev, in_held = P[P.set == "dev"], P[P.set == "heldout"]

    def categorical(var, levels):
        a, b = in_dev[var].astype(str), in_held[var].astype(str)
        counts = np.array([[int((a == l).sum()) for l in levels], [int((b == l).sum()) for l in levels]])
        nonzero = counts[:, counts.sum(0) > 0]
        p = fisher_exact(nonzero)[1] if nonzero.shape == (2, 2) else chi2_contingency(nonzero)[1]
        test_name = "Fisher exact" if nonzero.shape == (2, 2) else "chi-square"
        return [dict(variable=var, level=l, dev=f"{counts[0, i]} ({100 * counts[0, i] / len(a):.1f})",
                     heldout=f"{counts[1, i]} ({100 * counts[1, i] / len(b):.1f})", p=p if i == 0 else None,
                     test=test_name if i == 0 else None) for i, l in enumerate(levels)]

    rows = [dict(variable="Patients", dev=len(in_dev), heldout=len(in_held)),
            dict(variable="Examinations", dev=len(dev), heldout=len(test)),
            dict(variable="TP / TRC patients", dev=f"{int(in_dev.tp.sum())} / {int((1 - in_dev.tp).sum())}",
                 heldout=f"{int(in_held.tp.sum())} / {int((1 - in_held.tp).sum())}"),
            dict(variable="TP / TRC examinations", dev=f"{int(dev.y.sum())} / {int((1 - dev.y).sum())}",
                 heldout=f"{int(test.y.sum())} / {int((1 - test.y).sum())}")]
    a, b = in_dev.age_first_exam, in_held.age_first_exam
    rows.append(dict(variable="Age at first exam, y, mean ± SD", dev=f"{a.mean():.1f} ± {a.std():.1f}",
                     heldout=f"{b.mean():.1f} ± {b.std():.1f}", p=ttest_ind(a, b, equal_var=False).pvalue,
                     test="Welch t"))
    rows += categorical("sex", ["Male", "Female"])
    rows += categorical("mgmt", ["Methylated", "Unmethylated", "missing", "discordant"])
    rows += categorical("idh", ["Wild type", "Mutant", "missing", "discordant"])
    rows += categorical("n_exams", ["1", "2", "3", "4"])
    rows += categorical("any_bev28", ["True", "False"])
    a, b = in_dev.fu_from_first_exam_days.dropna(), in_held.fu_from_first_exam_days.dropna()
    rows.append(dict(variable="Follow-up from first exam, days, median [IQR] (n known)",
                     dev=f"{a.median():.0f} [{a.quantile(.25):.0f}-{a.quantile(.75):.0f}] (n={len(a)})",
                     heldout=f"{b.median():.0f} [{b.quantile(.25):.0f}-{b.quantile(.75):.0f}] (n={len(b)})",
                     p=mannwhitneyu(a, b).pvalue, test="Mann-Whitney U"))
    table1 = pd.DataFrame(rows)
    table1.to_csv(out / "table1_dev_vs_heldout.csv", index=False)

    # Treatment-related-change subtypes.
    trc = lab[lab.y == 0].copy()
    trc["subtype"] = trc[columns["trc_subtype"]].fillna("missing")
    subtypes_exam = pd.crosstab(trc.subtype, trc.set).assign(whole=lambda x: x.sum(1))
    trc_patients = trc.groupby("patient_id").agg(set=("set", "first"),
                                                 subtypes=("subtype", lambda s: " + ".join(sorted(set(s)))))
    subtypes_patient = pd.crosstab(trc_patients.subtypes, trc_patients.set).assign(whole=lambda x: x.sum(1))
    subtypes_exam.to_csv(out / "trc_subtypes_exam_level.csv")
    subtypes_patient.to_csv(out / "trc_subtypes_patient_level.csv")

    # Follow-up.
    follow_up = {}
    for name, part in (("whole", lab), ("dev", lab[lab.set == "dev"]), ("heldout", lab[lab.set == "heldout"])):
        e = part.fu_days.dropna()
        p_ = P.loc[part.patient_id.unique(), "fu_from_first_exam_days"].dropna()
        follow_up[name] = dict(
            exam_level=dict(n=int(len(e)), n_unknown=int(part.fu_days.isna().sum()), median=float(e.median()),
                            q1=float(e.quantile(.25)), q3=float(e.quantile(.75)), min=float(e.min()), max=float(e.max())),
            patient_from_first_exam=dict(n=int(len(p_)), median=float(p_.median()), q1=float(p_.quantile(.25)),
                                         q3=float(p_.quantile(.75))))
        for group, gx in (("TP", part[part.y == 1]), ("TRC", part[part.y == 0])):
            ge = gx.fu_days.dropna()
            follow_up[name][f"exam_level_{group}"] = dict(n=int(len(ge)), median=float(ge.median()),
                                                          q1=float(ge.quantile(.25)), q3=float(ge.quantile(.75)))

    # Misclassified held-out ADC+DSC patients.
    locked = load_json(root / "locked_analyses" / "locked_analyses.json")
    thresholds = locked["operating_points"]["ADC+DSC"]["thresholds_patient_level"]
    winner = load_json(root / "main" / "summary.json")["configs"]["ADC+DSC"]["winner"]["family"]
    held = pd.read_csv(root / "main" / "ADC+DSC" / "predictions" / f"{winner}_heldout_exam.csv").merge(
        lab[["case_id", "last_rt_days", columns["trc_subtype"], columns["idh"], "bev28"]], on="case_id")
    top = held.sort_values("prob", ascending=False).groupby("patient_id").head(1).set_index("patient_id")
    patient_y = held.groupby("patient_id").y.max()
    errors = []
    for rule, t in thresholds.items():
        for patient, r in top.iterrows():
            pred = int(r.prob >= t)
            if pred == patient_y[patient]:
                continue
            exams = held[held.patient_id == patient]
            errors.append(dict(threshold_rule=rule, threshold=t, patient_id=patient,
                               truth="TP" if patient_y[patient] else "TRC", error="FP" if pred else "FN",
                               patient_prob=r.prob, determining_exam=r.case_id, n_exams=len(exams),
                               rt_to_mri_days=(-r.last_rt_days if pd.notna(r.last_rt_days) else None),
                               rt_unknown_or_none=pd.isna(r.last_rt_days),
                               trc_subtypes=" + ".join(sorted(exams[columns["trc_subtype"]].dropna().unique())) or None,
                               idh_mutant=bool((exams[columns["idh"]] == "Mutant").any()),
                               bev_within_28d=bool(exams.bev28.any())))
    errors = pd.DataFrame(errors)
    errors.to_csv(out / "misclassified_heldout_ADC_DSC.csv", index=False)
    rt_summary = {}
    for rule, g in errors.groupby("threshold_rule"):
        v = g.rt_to_mri_days.dropna()
        rt_summary[rule] = dict(n_misclassified=len(g), n_FP=int((g.error == "FP").sum()),
                                n_FN=int((g.error == "FN").sum()), n_rt_known=int(len(v)),
                                rt_to_mri_median_days=float(v.median()) if len(v) else None,
                                rt_to_mri_range=[float(v.min()), float(v.max())] if len(v) else None,
                                n_within_90d=int((v <= 90).sum()), n_within_180d=int((v <= 180).sum()))

    # Supplementary feature-selection and hyperparameter tables for every model run.
    stage_rows, parameter_rows, hyper_rows = [], [], []
    for summary_path in sorted(root.glob("*/summary.json")):
        run = summary_path.parent.name
        summary = load_json(summary_path)
        for c, v in summary["configs"].items():
            p = v["fs_params"]
            cache = load_json(summary_path.parent / c / "fs_cache_per_fold.json")
            names = cache["feature_names"]
            for f in range(settings["cv_folds"]):
                st = cache[f"fold{f}|q={p['q']}|cap={p['cap']}"]
                ranked = [names[i] for i in st["by_m"][str(p["m"])]["ranked"][:p["k"]]]
                stage_rows.append(dict(run=run, config=c, fold=f, n_input=len(names), n_mwu_p05=st["n_mwu_p05"],
                                       n_fdr_q=st["n_fdr"], n_after_cap=st["n_pool"], n_mrmr=min(p["m"], st["n_pool"]),
                                       n_final_k=len(ranked), fdr_fallback=st["fdr_fallback"],
                                       features="; ".join(ranked)))
            final = load_json(summary_path.parent / c / "final_feature_selection.json")
            st = final["stages"]
            stage_rows.append(dict(run=run, config=c, fold="final_fit", n_input=len(names), n_mwu_p05=st["n_mwu_p05"],
                                   n_fdr_q=st["n_fdr"], n_after_cap=st["n_pool"], n_mrmr=len(st["mrmr_selected"]),
                                   n_final_k=len(final["final_features"]), fdr_fallback=st["fdr_fallback"],
                                   features="; ".join(final["final_features"])))
            parameter_rows.append(dict(run=run, config=c, q=p["q"], cap=p["cap"], m=p["m"], k=p["k"],
                                       winner=v["winner"]["family"],
                                       final_features="; ".join(v["winner"]["final_features"])))
            for family, fv in v["families"].items():
                hyper_rows.append(dict(run=run, config=c, family=family, best_params=json.dumps(fv["best_params"]),
                                       oof_patient_auc=fv["oof_patient_auc"],
                                       heldout_patient_auc=fv["heldout_patient_auc"]))
    pd.DataFrame(stage_rows).to_csv(out / "supplementary_feature_selection_stages.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(out / "supplementary_feature_selection_parameters.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(out / "supplementary_best_hyperparameters.csv", index=False)
    pd.DataFrame([dict(family=f, search_space=json.dumps(M.SEARCH_SPACES[f])) for f in M.FAMILIES]) \
      .to_csv(out / "supplementary_search_spaces.csv", index=False)

    status_counts = lambda var: {s: P[P.set == s][var].value_counts().to_dict() for s in ("dev", "heldout")} \
        | {"whole": P[var].value_counts().to_dict()}
    save_json(dict(trc_subtypes_exam=subtypes_exam.to_dict(), trc_subtypes_patient=subtypes_patient.to_dict(),
                   follow_up_days=follow_up, misclassified_ADC_DSC_rt_interval=rt_summary,
                   mgmt_patients=status_counts("mgmt"), idh_patients=status_counts("idh")),
              out / "tables_summary.json")
    print(table1.to_string())


if __name__ == "__main__":
    main()
