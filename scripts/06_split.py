"""Create the fixed patient-level development / held-out split and report its composition.

    python scripts/06_split.py --feature-table data/features.csv
"""
from __future__ import annotations

import argparse
import json

import radiomics_input_scope  # noqa: F401  (thread limits)
import numpy as np
import pandas as pd

from radiomics_input_scope import data as D
from radiomics_input_scope.config import add_common_arguments, output_dir, save_json, settings_from_args


def main() -> None:
    args = add_common_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    settings = settings_from_args(args)
    table = D.load_feature_table(settings["paths"]["feature_table"])
    dev, test = D.locked_split(table, settings)
    counts = D.split_counts(dev, test)
    out = output_dir(settings, "split")
    save_json({"counts": counts, "seed": settings["seed"], "test_size": settings["split"]["test_size"]},
              out / "split_summary.json")
    pd.DataFrame({"case_id": table.case_id, "patient_id": table.patient_id, "y": table.y,
                  "set": np.where(table.patient_id.isin(dev.patient_id), "dev", "heldout")}) \
      .to_csv(out / "split_exams.csv", index=False)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
