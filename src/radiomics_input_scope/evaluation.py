"""Discrimination, paired comparisons, calibration, operating points and decision curves.

Patient-level probability = maximum over the patient's exams; patient label = maximum exam label.
Bootstrap samples resample patients (exam-level statistics are therefore patient-clustered).
"""
from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.proportion import proportion_confint


def patient_level(df: pd.DataFrame, column: str = "prob") -> pd.DataFrame:
    return df.groupby("patient_id").agg(y=("y", "max"), prob=(column, "max"))


def patient_auc(df: pd.DataFrame) -> float:
    g = patient_level(df)
    return roc_auc_score(g.y, g.prob)


def bootstrap_auc_ci(df: pd.DataFrame, level: str, n: int, seed: int) -> tuple[list[float], int]:
    """Percentile 95% CI of the AUC over `n` patient-resampled bootstrap samples (one-class samples skipped)."""
    rng = np.random.default_rng(seed)
    patients = df.patient_id.unique()
    by_patient = {k: v for k, v in df.groupby("patient_id")}
    per_patient = patient_level(df)
    values, skipped = [], 0
    for _ in range(n):
        sample = rng.choice(patients, len(patients), replace=True)
        if level == "patient":
            b = per_patient.loc[sample]
            yy, pp = b.y.values, b.prob.values
        else:
            b = pd.concat([by_patient[x] for x in sample])
            yy, pp = b.y.values, b.prob.values
        if len(np.unique(yy)) < 2:
            skipped += 1
            continue
        values.append(roc_auc_score(yy, pp))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))], skipped


def resample_patients(df: pd.DataFrame, n: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (sampled patient IDs, exam-row indices) for patient-resampled bootstrap samples."""
    rng = np.random.default_rng(seed)
    patients = df.patient_id.unique()
    rows = {p: np.where(df.patient_id.values == p)[0] for p in patients}
    for _ in range(n):
        sample = rng.choice(patients, len(patients), replace=True)
        yield sample, np.concatenate([rows[p] for p in sample])


def auc_with_ci(df: pd.DataFrame, level: str, n: int, seed: int) -> dict[str, Any]:
    """Point AUC with a percentile bootstrap CI; `level` is 'patient' (max) or 'exam' (patient-clustered)."""
    per_patient = patient_level(df)
    point = roc_auc_score(per_patient.y, per_patient.prob) if level == "patient" else roc_auc_score(df.y, df.prob)
    values, skipped = [], 0
    for sample, rows in resample_patients(df, n, seed):
        if level == "patient":
            b = per_patient.loc[sample]
            yy, pp = b.y.values, b.prob.values
        else:
            yy, pp = df.y.values[rows], df.prob.values[rows]
        if len(np.unique(yy)) < 2:
            skipped += 1
            continue
        values.append(roc_auc_score(yy, pp))
    return dict(auc=float(point), ci95=[float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
                n_boot=n, skipped_one_class=skipped, n_exams=int(len(df)), n_patients=int(df.patient_id.nunique()),
                n_pos_patients=int(per_patient.y.sum()), n_neg_patients=int((1 - per_patient.y).sum()))


def paired_delta(df_a: pd.DataFrame, df_b: pd.DataFrame, level: str, n: int, seed: int) -> dict[str, Any]:
    """AUC(a) - AUC(b) on the same exams: observed difference, percentile CI and two-sided bootstrap p
    (twice the smaller tail of the bootstrap distribution of the difference)."""
    a = df_a.set_index("case_id")
    b = df_b.set_index("case_id").loc[a.index]
    base = a[["patient_id", "y"]].assign(pa=a.prob.values, pb=b.prob.values).reset_index()
    if level == "patient":
        g = base.groupby("patient_id").agg(y=("y", "max"), pa=("pa", "max"), pb=("pb", "max"))
        observed = roc_auc_score(g.y, g.pa) - roc_auc_score(g.y, g.pb)
    else:
        observed = roc_auc_score(base.y, base.pa) - roc_auc_score(base.y, base.pb)
    deltas, skipped = [], 0
    for sample, rows in resample_patients(base, n, seed):
        if level == "patient":
            s = g.loc[sample]
            yy, xa, xb = s.y.values, s.pa.values, s.pb.values
        else:
            yy, xa, xb = base.y.values[rows], base.pa.values[rows], base.pb.values[rows]
        if len(np.unique(yy)) < 2:
            skipped += 1
            continue
        deltas.append(roc_auc_score(yy, xa) - roc_auc_score(yy, xb))
    deltas = np.array(deltas)
    p = float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))
    return dict(observed_delta=float(observed),
                ci95_percentile=[float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
                bootstrap_mean_delta=float(deltas.mean()), p_two_sided=p, n_boot=n, n_used=int(len(deltas)),
                skipped_one_class=skipped)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_metrics(y: np.ndarray, p: np.ndarray, reference_prevalence: float) -> dict[str, float]:
    """Calibration slope, calibration-in-the-large, Brier score and skill (reference = development
    prevalence), integrated calibration index (lowess, frac 2/3) and observed:expected ratio."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = logit(p)
    slope = float(LogisticRegression(C=np.inf, max_iter=10000).fit(lp.reshape(-1, 1), y).coef_[0, 0])
    nll = lambda a: -np.sum(y * (a + lp) - np.log1p(np.exp(a + lp)))
    intercept = float(minimize_scalar(nll, bounds=(-10, 10), method="bounded").x)
    brier = float(np.mean((y - p) ** 2))
    reference = float(np.mean((y - reference_prevalence) ** 2))
    smoothed = lowess(y, p, frac=2 / 3, it=0, return_sorted=False)
    return dict(slope=slope, intercept_citl=intercept, brier=brier, brier_reference_dev_prevalence=reference,
                brier_skill_score=1 - brier / reference, ici=float(np.mean(np.abs(smoothed - p))),
                o_e=float(y.sum() / p.sum()))


def calibration_with_ci(y: np.ndarray, p: np.ndarray, reference_prevalence: float, n: int,
                        seed: int) -> dict[str, Any]:
    point = calibration_metrics(y, p, reference_prevalence)
    rng = np.random.default_rng(seed)
    samples, skipped = {k: [] for k in point}, 0
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            skipped += 1
            continue
        try:
            metrics = calibration_metrics(y[i], p[i], reference_prevalence)
        except Exception:
            skipped += 1
            continue
        for k, v in metrics.items():
            samples[k].append(v)
    out: dict[str, Any] = {k: dict(value=v, ci95=[float(np.nanpercentile(samples[k], 2.5)),
                                                 float(np.nanpercentile(samples[k], 97.5))]) for k, v in point.items()}
    return out | {"n_boot": n, "skipped": skipped}


def development_thresholds(y: np.ndarray, p: np.ndarray, min_sensitivity: float = 0.85) -> tuple[float, float]:
    """Youden threshold and the highest threshold with sensitivity >= `min_sensitivity`."""
    fpr, tpr, thresholds = roc_curve(y, p)
    finite = np.isfinite(thresholds)
    youden = float(thresholds[finite][np.argmax((tpr - fpr)[finite])])
    sensitive = thresholds[finite][tpr[finite] >= min_sensitivity]
    return youden, float(sensitive.max())


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [np.nan, np.nan]
    lo, hi = proportion_confint(k, n, method="wilson")
    return [float(lo), float(hi)]


def confusion_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    ratio = lambda a, b: a / b if b else np.nan
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
                ppv=ratio(tp, tp + fp), npv=ratio(tn, tn + fn),
                balanced_accuracy=(ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2)


def operating_point_patient(g: pd.DataFrame, threshold: float, n: int, seed: int) -> dict[str, Any]:
    """Patient-level metrics at a threshold: Wilson CIs for proportions, bootstrap CI for balanced accuracy."""
    y, pred = g.y.values, (g.prob.values >= threshold).astype(int)
    m = confusion_metrics(y, pred)
    out: dict[str, Any] = {k: m[k] for k in ("tp", "fn", "tn", "fp")}
    for k, (num, den) in dict(sensitivity=(m["tp"], m["tp"] + m["fn"]), specificity=(m["tn"], m["tn"] + m["fp"]),
                              ppv=(m["tp"], m["tp"] + m["fp"]), npv=(m["tn"], m["tn"] + m["fn"])).items():
        out[k] = dict(value=m[k], ci95_wilson=wilson(num, den), n=f"{num}/{den}")
    rng = np.random.default_rng(seed)
    balanced = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        balanced.append(confusion_metrics(y[i], pred[i])["balanced_accuracy"])
    out["balanced_accuracy"] = dict(value=m["balanced_accuracy"],
                                    ci95_bootstrap=[float(np.percentile(balanced, 2.5)),
                                                    float(np.percentile(balanced, 97.5))])
    return out


def operating_point_exam(df: pd.DataFrame, threshold: float, n: int, seed: int) -> dict[str, Any]:
    """Exam-level metrics at a threshold with patient-clustered bootstrap CIs."""
    y, pred = df.y.values, (df.prob.values >= threshold).astype(int)
    m = confusion_metrics(y, pred)
    samples = {k: [] for k in ("sensitivity", "specificity", "ppv", "npv", "balanced_accuracy")}
    for _, rows in resample_patients(df, n, seed):
        if len(np.unique(y[rows])) < 2:
            continue
        mm = confusion_metrics(y[rows], pred[rows])
        for k in samples:
            samples[k].append(mm[k])
    out: dict[str, Any] = {k: m[k] for k in ("tp", "fn", "tn", "fp")}
    for k in samples:
        out[k] = dict(value=m[k], ci95_patient_clustered=[float(np.nanpercentile(samples[k], 2.5)),
                                                          float(np.nanpercentile(samples[k], 97.5))])
    return out


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    n = len(y)
    tp = ((p >= threshold) & (y == 1)).sum()
    fp = ((p >= threshold) & (y == 0)).sum()
    return tp / n - fp / n * threshold / (1 - threshold)
