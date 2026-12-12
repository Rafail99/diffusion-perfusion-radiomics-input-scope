"""Seed stability: the full main analysis repeated with pipeline seeds 1-20.

The pipeline seed sets the CV folds, the inner permutation-importance hold-out and forest, Optuna and the
estimators; the patient split and the bootstrap keep seed 42. Every seed is reported. Seeds whose run is
already complete are skipped, so the script can be resumed. Output: outputs/seed_stability/.

    python scripts/13_seed_stability.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd

from radiomics_input_scope.config import add_common_arguments, load_json, save_json, settings_from_args
from radiomics_input_scope.runs import train_and_explain


def summarise(base: Path) -> dict:
    rows = []
    for seed_dir in sorted(base.glob("seed_*")):
        summary_path, shap_path = seed_dir / "summary.json", seed_dir / "shap_sequence_shares.json"
        if not summary_path.exists():
            continue
        summary = load_json(summary_path)
        shares = load_json(shap_path)["configs"] if shap_path.exists() else {}
        for name, config in summary["configs"].items():
            w, p = config["winner"], config["fs_params"]
            rows.append(dict(seed=summary["pipeline_seed"], config=name, winner=w["family"],
                             oof_patient_auc=w["oof_patient_auc"], heldout_patient_auc=w["heldout_patient_auc"],
                             heldout_exam_auc=w["heldout_exam_auc"], q=p["q"], cap=p["cap"], m=p["m"], k=p["k"],
                             shap=json.dumps(shares.get(name, {}).get("sequence_share", {}))))
    table = pd.DataFrame(rows).sort_values(["config", "seed"])
    table.to_csv(base / "seed_stability_all_seeds.csv", index=False)

    out: dict = {"n_seeds": int(table.seed.nunique()), "seeds": sorted(table.seed.unique().tolist()), "configs": {}}
    for name, g in table.groupby("config"):
        entry = {}
        for metric in ("oof_patient_auc", "heldout_patient_auc", "heldout_exam_auc"):
            x = g[metric].to_numpy()
            entry[metric] = dict(median=float(np.median(x)), q1=float(np.percentile(x, 25)),
                                 q3=float(np.percentile(x, 75)), min=float(x.min()), max=float(x.max()))
        entry["winner_counts"] = g.winner.value_counts().to_dict()
        entry["fs_params_counts"] = g.apply(lambda r: f"q={r.q},cap={r.cap},m={r.m},k={r.k}", axis=1) \
                                     .value_counts().to_dict()
        out["configs"][name] = entry
    heldout = table.pivot(index="seed", columns="config", values="heldout_patient_auc")
    oof = table.pivot(index="seed", columns="config", values="oof_patient_auc")
    out["n_seeds_heldout_ADC+DSC>DWI+ADC+DSC>All5"] = int(((heldout["ADC+DSC"] > heldout["DWI+ADC+DSC"])
                                                          & (heldout["DWI+ADC+DSC"] > heldout["All5"])).sum())
    out["n_seeds_heldout_ADC+DSC>All5"] = int((heldout["ADC+DSC"] > heldout["All5"]).sum())
    out["n_seeds_All5_highest_oof"] = int(((oof["All5"] > oof["ADC+DSC"]) & (oof["All5"] > oof["DWI+ADC+DSC"])).sum())
    save_json(out, base / "seed_stability_summary.json")
    return out


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    args = parser.parse_args()
    settings = settings_from_args(args)
    base = Path(settings["paths"]["output_dir"]) / "seed_stability"
    for seed in args.seeds:
        run = f"seed_stability/seed_{seed:02d}"
        if (Path(settings["paths"]["output_dir"]) / run / "shap_sequence_shares.json").exists():
            print(f"seed {seed}: already complete")
            continue
        print(f"seed {seed}", flush=True)
        train_and_explain(settings, run, settings["configurations"], pipeline_seed=seed)
    print(json.dumps(summarise(base), indent=1))


if __name__ == "__main__":
    main()
