"""Assemble and check the enhancing-only (label 3) feature table before modeling.

Input: features extracted with 01_extract_features.py (`--mask-label 3 --exclude-cases ...`).
A feature that is missing or non-finite in any exam stops the script (no silent imputation or dropping).
Patient and label columns are copied from the main feature table.

    python scripts/05_build_enhancing_table.py --enhancing-features outputs/enhancing/features_label3_raw.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd

from radiomics_input_scope import data as D
from radiomics_input_scope.config import add_common_arguments, output_dir, save_json, settings_from_args

SEQUENCES = ["t1ce", "flair", "dwi", "adc", "dsc"]


def main() -> None:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--enhancing-features", required=True, nargs="+",
                        help="Label-3 feature CSV(s) from 01_extract_features.py.")
    args = parser.parse_args()
    settings = settings_from_args(args)
    work = output_dir(settings, "enhancing")

    table = pd.concat([pd.read_csv(p) for p in args.enhancing_features], ignore_index=True)
    excluded_file = work / "excluded_exams.txt"
    excluded = excluded_file.read_text().split() if excluded_file.exists() else []
    main_table = D.load_feature_table(settings["paths"]["feature_table"]).drop(columns="y")
    qc = {"n_rows": len(table), "expected_rows": len(main_table) - len(excluded), "n_excluded_exams": len(excluded),
          "duplicate_case_ids": int(table.case_id.duplicated().sum()),
          "features_per_sequence": {s: sum(c.startswith(s + "__") for c in table.columns) for s in SEQUENCES}}
    columns = [c for c in table.columns if c.split("__")[0] in SEQUENCES]
    X = table[columns].apply(pd.to_numeric, errors="coerce")
    nonfinite = X.columns[~np.isfinite(X.to_numpy(float)).all(0)].tolist()
    qc["n_nonfinite_features"] = len(nonfinite)
    qc["nonfinite_features"] = nonfinite[:50]
    qc["n_constant_features"] = int((X.nunique() <= 1).sum())
    check_file = work / "label_check_per_exam.csv"
    if check_file.exists():
        qc["label3_voxels"] = pd.read_csv(check_file).set_index("case_id").loc[table.case_id, "n_vox_label3"] \
                                .describe().to_dict()
    save_json(qc, work / "enhancing_table_qc.json")
    print(json.dumps(qc, indent=1, default=str))
    if qc["n_rows"] != qc["expected_rows"] or qc["duplicate_case_ids"]:
        raise ValueError("unexpected number of exams or duplicated exams")
    if any(v != settings["features_per_sequence"] for v in qc["features_per_sequence"].values()):
        raise ValueError("unexpected number of features per sequence")
    if nonfinite:
        raise ValueError("non-finite features present: decide how to handle them before modeling")

    meta_columns = [c for c in main_table.columns if "__" not in c and c != "case_id"] \
        + [c for c in main_table.columns if c.startswith("clinical__")]
    meta = main_table.set_index("case_id").loc[table.case_id, meta_columns].reset_index()
    out = pd.concat([meta.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    path = Path(settings["paths"]["enhancing_feature_table"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print("wrote", path, out.shape)


if __name__ == "__main__":
    main()
