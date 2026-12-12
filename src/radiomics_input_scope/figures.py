"""Publication figures (600 dpi PNG and PDF), drawn from saved model outputs.

- ROC, calibration and decision curves of the held-out patients with patient-bootstrap 95% bands.
- Misclassified held-out patients: T1CE, FLAIR, DWI, ADC and CBF on the exam that determines the patient
  probability, axial slice with the largest lesion cross-section, radiological convention, lesion outline.
- SHAP feature importance and sequence shares of the three configurations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from statsmodels.nonparametric.smoothers_lowess import lowess

from .config import load_json

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})

LABEL = {"ADC+DSC": "ADC + DSC", "DWI+ADC+DSC": "DWI + ADC + DSC", "All5": "All 5 sequences"}
COLOR = {"ADC+DSC": "#1f5fa8", "DWI+ADC+DSC": "#d9822b", "All5": "#6b6b6b"}
SEQUENCE_COLOR = {"dsc": "#c0392b", "adc": "#1f5fa8", "dwi": "#7d3c98", "t1ce": "#3d3d3d", "flair": "#1e8449"}
SEQUENCE_NAME = {"dsc": "DSC-CBF", "adc": "ADC", "dwi": "DWI", "t1ce": "T1CE", "flair": "FLAIR"}
FAMILY_NAME = {"mlp": "MLP", "svm_rbf": "SVM (RBF)", "adaboost": "AdaBoost", "bagged_trees": "bagged trees",
               "extra_trees": "extra trees", "random_forest": "random forest", "logistic_l2": "logistic (L2)",
               "logistic_l1": "logistic (L1)", "elastic_net": "elastic net", "lda_shrinkage": "LDA (shrinkage)",
               "qda": "QDA", "gaussian_nb": "Gaussian NB", "knn": "KNN", "svm_linear": "SVM (linear)",
               "decision_tree": "decision tree", "gradient_boosting": "gradient boosting",
               "hist_gradient_boosting": "hist. gradient boosting"}
IMAGE_COLUMNS = [("t1ce", "T1CE"), ("flair", "FLAIR"), ("dwi", "DWI b=4000"), ("adc", "ADC"), ("dsc", "DSC-CBF")]


def save(fig, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _heldout_patient(run_dir: Path, summary: dict, config: str) -> pd.DataFrame:
    winner = summary["configs"][config]["winner"]["family"]
    held = pd.read_csv(run_dir / config / "predictions" / f"{winner}_heldout_exam.csv")
    return held.groupby("patient_id").agg(y=("y", "max"), prob=("prob", "max"))


def roc_calibration_dca(run_dir: Path, locked: dict[str, Any], dca: pd.DataFrame, configs: list[str],
                        out_dir: Path, seed: int, n_boot: int = 2000) -> None:
    summary = load_json(run_dir / "summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    grid = np.linspace(0, 1, 101)
    for index, c in enumerate(configs):
        g = _heldout_patient(run_dir, summary, c)
        y, p = g.y.values, g.prob.values
        fpr, tpr, _ = roc_curve(y, p)
        rng = np.random.default_rng(seed)
        roc_band, cal_band = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2:
                continue
            f, t, _ = roc_curve(y[i], p[i])
            roc_band.append(np.interp(grid, f, t))
            o = np.argsort(p[i])
            cal_band.append(np.interp(grid, p[i][o], lowess(y[i], p[i], frac=2 / 3, it=0, return_sorted=False)[o],
                                      left=np.nan, right=np.nan))
        roc_band = np.array(roc_band)
        auc = locked["heldout_auc"][c]["patient"]
        ax[0].fill_between(grid, np.percentile(roc_band, 2.5, 0), np.percentile(roc_band, 97.5, 0),
                           color=COLOR[c], alpha=0.15, lw=0)
        ax[0].step(fpr, tpr, where="post", color=COLOR[c], lw=2,
                   label=f"{LABEL[c]}: {auc['auc']:.3f} ({auc['ci95'][0]:.3f}–{auc['ci95'][1]:.3f})")
        cal_band = np.array(cal_band)
        o = np.argsort(p)
        smoothed = lowess(y, p, frac=2 / 3, it=0, return_sorted=False)
        with np.errstate(all="ignore"):
            lo, hi = np.nanpercentile(cal_band, 2.5, 0), np.nanpercentile(cal_band, 97.5, 0)
        in_range = (grid >= p.min()) & (grid <= p.max())
        ax[1].fill_between(grid[in_range], lo[in_range], hi[in_range], color=COLOR[c], alpha=0.15, lw=0)
        ax[1].plot(p[o], smoothed[o], color=COLOR[c], lw=2, label=LABEL[c])
        ax[1].plot(p, np.full_like(p, -0.04) - 0.03 * index, "|", color=COLOR[c], ms=6)
    ax[0].plot([0, 1], [0, 1], ":", color="0.5")
    ax[0].set(xlabel="1 − specificity", ylabel="Sensitivity", title="A  ROC, held-out patients",
              xlim=(0, 1), ylim=(0, 1.01))
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), title="AUC (95% CI)", title_fontsize=9,
                 frameon=False)
    ax[1].plot([0, 1], [0, 1], ":", color="0.5")
    ax[1].set(xlabel="Predicted probability (patient max)", ylabel="Observed proportion (lowess)",
              title="B  Calibration", xlim=(0, 1), ylim=(-0.12, 1.05))
    ax[1].legend(loc="upper left", frameon=False)
    for c in configs:
        x = dca[dca.config == c]
        ax[2].fill_between(x.threshold, x.nb_ci_lo, x.nb_ci_hi, color=COLOR[c], alpha=0.15, lw=0)
        ax[2].plot(x.threshold, x.net_benefit, color=COLOR[c], lw=2, label=LABEL[c])
    x = dca[dca.config == configs[0]]
    ax[2].plot(x.threshold, x.treat_all, "--", color="k", lw=1.2, label="Treat all")
    ax[2].axhline(0, color="k", lw=1.2, ls=":", label="Treat none")
    ax[2].set(xlabel="Threshold probability", ylabel="Net benefit", title="C  Decision curves", xlim=(0.3, 0.8),
              ylim=(min(-0.15, dca.nb_ci_lo.min()), max(0.75, dca.nb_ci_hi.max())))
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out_dir, "Figure2_ROC_calibration_DCA")


def _pretty_feature(name: str) -> str:
    sequence, rest = name.split("__", 1)
    image_filter, feature_class, feature = rest.split("_", 2)
    if image_filter.startswith("log"):
        image_filter = image_filter.replace("log-sigma-", "LoG σ=").replace("-mm-3D", " mm").replace("-", ".", 1)
    feature_class = "first-order" if feature_class == "firstorder" else feature_class.upper()
    return f"{SEQUENCE_NAME[sequence]} | {image_filter} | {feature_class} | {feature}"


def shap_panels(run_dir: Path, configurations: dict[str, list[str]], out_dir: Path) -> None:
    summary = load_json(run_dir / "summary.json")
    shares = load_json(run_dir / "shap_sequence_shares.json")["configs"]
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 2, width_ratios=[4.2, 1], hspace=0.45, wspace=0.08)
    for r, c in enumerate(configurations):
        importance = pd.read_csv(run_dir / c / "shap_feature_importance.csv").sort_values("mean_abs_shap")
        a = fig.add_subplot(gs[r, 0])
        a.barh(range(len(importance)), importance.mean_abs_shap, color=[SEQUENCE_COLOR[s] for s in importance.sequence])
        a.set_yticks(range(len(importance)), [_pretty_feature(n) for n in importance.feature], fontsize=9)
        a.set_xlabel("Mean |SHAP| (development exams)")
        winner = FAMILY_NAME[summary["configs"][c]["winner"]["family"]]
        a.set_title(f"{'ABC'[r]}  {LABEL[c]} — {winner}", loc="left")
        a.spines[["top", "right"]].set_visible(False)
        share = shares[c]["sequence_share"]
        b = fig.add_subplot(gs[r, 1])
        sequences = [s for s in ("t1ce", "flair", "dwi", "adc", "dsc") if s in configurations[c]]
        values = [100 * share.get(s, 0.0) for s in sequences]
        b.barh(range(len(sequences)), values, color=[SEQUENCE_COLOR[s] for s in sequences])
        b.set_yticks(range(len(sequences)), [SEQUENCE_NAME[s] for s in sequences])
        for i, v in enumerate(values):
            if v > 70:
                b.text(v - 3, i, f"{v:.1f}%", va="center", ha="right", fontsize=9, color="white", fontweight="bold")
            else:
                b.text(v + 2, i, f"{v:.1f}%", va="center", fontsize=9)
        b.set_xlim(0, 115)
        b.set_xlabel("Sequence share (%)")
        b.spines[["top", "right"]].set_visible(False)
    save(fig, out_dir, "Figure5_SHAP_three_configurations")


def _canonical(path: str) -> np.ndarray:
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)


def misclassified_panel(rows: pd.DataFrame, manifest: pd.DataFrame, out_dir: Path, name: str, title: str) -> None:
    """One row per misclassified patient; `manifest` is indexed by case_id with image and mask paths."""
    if not len(rows):
        return
    fig, axs = plt.subplots(len(rows), 5, figsize=(13, 2.9 * len(rows) + 0.6), squeeze=False)
    for r, (_, m) in enumerate(rows.iterrows()):
        case = m.determining_exam
        mask = _canonical(manifest.loc[case, "mask"]) > 0
        z = int(np.argmax(mask.sum(axis=(0, 1))))
        reference = _canonical(manifest.loc[case, "t1ce"])[::-1, :, z].T
        yy, xx = np.where(reference != 0)
        pad = 6
        r0, r1 = max(yy.min() - pad, 0), min(yy.max() + pad, reference.shape[0])
        c0, c1 = max(xx.min() - pad, 0), min(xx.max() + pad, reference.shape[1])
        for j, (column, label) in enumerate(IMAGE_COLUMNS):
            image = _canonical(manifest.loc[case, column])
            if image.shape != mask.shape:
                raise ValueError(f"{case}: {column} and mask grids differ")
            # RAS canonical orientation; flipping x gives the radiological convention.
            section = image[::-1, :, z].T[r0:r1, c0:c1]
            outline = mask[::-1, :, z].T[r0:r1, c0:c1]
            brain = section[np.isfinite(section) & (section != 0)]
            lo, hi = np.percentile(brain, [1, 99]) if brain.size else (0, 1)
            a = axs[r, j]
            a.imshow(section, cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest")
            contour = a.contour(outline.astype(float), levels=[0.5], colors="#ffd400", linewidths=1.6, origin="lower")
            for collection in contour.collections if hasattr(contour, "collections") else [contour]:
                collection.set_path_effects([pe.Stroke(linewidth=3.0, foreground="black"), pe.Normal()])
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(label, fontsize=12, fontweight="bold")
            if j == 0:
                a.text(0.03, 0.97, "R", transform=a.transAxes, color="white", fontsize=12, fontweight="bold", va="top")
                info = (f"{r + 1}. {m.patient_id}\n{m.truth} → {m.error}, p = {m.patient_prob:.3f}\n"
                        f"exam {case.rsplit('_', 1)[1]}, {int(m.n_exams)} exam(s)")
                extra = []
                if isinstance(m.trc_subtypes, str):
                    extra.append(m.trc_subtypes)
                if m.idh_mutant:
                    extra.append("IDH-mutant")
                if m.bev_within_28d:
                    extra.append("bevacizumab ≤28 d")
                if extra:
                    info += "\n" + "; ".join(extra)
                a.set_ylabel(info, fontsize=10, rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    save(fig, out_dir, name)
