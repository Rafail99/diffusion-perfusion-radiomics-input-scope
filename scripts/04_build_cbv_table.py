"""Build the modeling table in which the DSC-CBF features (`dsc__`) are replaced by CBV features (`cbv__`).

Input: CBV features extracted with 01_extract_features.py (`--sequences cbv`, same whole-lesion mask).
All other columns are copied unchanged from the main feature table. Checks: same exams, 1223 features,
no missing or constant features, shape features identical to the CBF table (same mask).

    python scripts/04_build_cbv_table.py --cbv-features outputs/cbv/features_cbv_only.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from radiomics_input_scope import data as D
from radiomics_input_scope.config import add_common_arguments, save_json, settings_from_args


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--cbv-features", required=True, nargs="+", help="CBV feature CSV(s) from 01_extract_features.py.")
    args = parser.parse_args()
    settings = settings_from_args(args)

    cbv = pd.concat([pd.read_csv(p) for p in args.cbv_features], ignore_index=True)
    columns = [c for c in cbv.columns if c.startswith("cbv__")]
    cbv = cbv[["case_id"] + columns]
    main_table = D.load_feature_table(settings["paths"]["feature_table"]).drop(columns="y")
    qc = {"n_rows": len(cbv), "n_features": len(columns), "duplicate_case_ids": int(cbv.case_id.duplicated().sum()),
          "case_ids_match_main": set(cbv.case_id) == set(main_table.case_id)}
    if not (qc["n_rows"] == len(main_table) and qc["n_features"] == settings["features_per_sequence"]
            and qc["case_ids_match_main"] and not qc["duplicate_case_ids"]):
        raise ValueError(f"CBV feature table failed checks: {qc}")
    cbv = cbv.set_index("case_id").loc[main_table.case_id].reset_index()
    X = cbv.drop(columns="case_id").astype(float)
    qc["n_missing_values"] = int(X.isna().sum().sum())
    qc["n_constant_features"] = int((X.nunique() <= 1).sum())
    shape = [c for c in X.columns if "_shape_" in c]
    qc["shape_identical_to_cbf_table"] = bool(np.allclose(
        X[shape].to_numpy(), main_table[["dsc__" + c[5:] for c in shape]].to_numpy(), rtol=1e-9))
    first_order = [c for c in X.columns if "original_firstorder" in c]
    rho = [spearmanr(X[c], main_table["dsc__" + c[5:]]).statistic for c in first_order]
    qc["spearman_cbv_vs_cbf_original_firstorder"] = {"median": float(np.nanmedian(rho)), "min": float(np.nanmin(rho)),
                                                     "max": float(np.nanmax(rho)), "n": len(rho)}

    table = pd.concat([main_table.drop(columns=[c for c in main_table.columns if c.startswith("dsc__")])
                       .reset_index(drop=True), cbv.drop(columns="case_id")], axis=1)
    out = Path(settings["paths"]["cbv_feature_table"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    save_json(qc, out.parent / "cbv_table_qc.json")
    print(json.dumps(qc, indent=1))


if __name__ == "__main__":
    main()
