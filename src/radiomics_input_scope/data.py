"""Feature table loading, the fixed patient-level split and cross-validation folds."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

POSITIVE_CLASS = "true_progression"
NEGATIVE_CLASS = "treatment_related_change"


def load_feature_table(path: str) -> pd.DataFrame:
    """Read a feature table and add the binary outcome `y` (1 = tumor-positive, 0 = treatment-related change)."""
    table = pd.read_csv(path)
    classes = set(table["initial_class"])
    if classes != {POSITIVE_CLASS, NEGATIVE_CLASS}:
        raise ValueError(f"initial_class must contain exactly {POSITIVE_CLASS!r} and {NEGATIVE_CLASS!r}, got {classes}")
    table["y"] = (table["initial_class"] == POSITIVE_CLASS).astype(int)
    return table


def feature_columns(table: pd.DataFrame, sequences: list[str], per_sequence: int | None = None) -> list[str]:
    """Radiomic feature columns (prefix `<sequence>__`) of the given sequences, in table order."""
    columns: list[str] = []
    for sequence in sequences:
        found = [c for c in table.columns if c.startswith(sequence + "__")]
        if per_sequence is not None and len(found) != per_sequence:
            raise ValueError(f"{sequence}: expected {per_sequence} feature columns, found {len(found)}")
        columns += found
    return columns


def split_counts(dev: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, int]]:
    def count(part: pd.DataFrame) -> dict[str, int]:
        patient_label = part.groupby("patient_id")["y"].max()
        return dict(exams=len(part), patients=int(part.patient_id.nunique()), TP_exams=int(part.y.sum()),
                    TRC_exams=int((1 - part.y).sum()), TP_patients=int(patient_label.sum()),
                    TRC_patients=int((1 - patient_label).sum()))
    return {"dev": count(dev), "heldout": count(test)}


def locked_split(table: pd.DataFrame, settings: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patient-level development / held-out split.

    Unique patients are sorted by ID; the patient label is the maximum exam label; the split is
    stratified on that label with `train_test_split(test_size, random_state=seed)`.
    """
    patient_label = table.groupby("patient_id")["y"].max().sort_index()
    dev_ids, test_ids = train_test_split(patient_label.index.to_numpy(), test_size=settings["split"]["test_size"],
                                         stratify=patient_label.values, random_state=settings["seed"])
    dev = table[table.patient_id.isin(dev_ids)].copy()
    test = table[table.patient_id.isin(test_ids)].copy()
    expected = settings["split"].get("expected_counts")
    if expected and split_counts(dev, test) != expected:
        raise ValueError(f"split counts {split_counts(dev, test)} differ from expected {expected}")
    return dev, test


def split_like(table: pd.DataFrame, reference: pd.DataFrame,
               settings: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the split derived from `reference` (the full cohort) to `table`, matched on case_id.

    Used for tables that cover a subset of the cohort's exams (e.g. an ROI that is empty in some exams).
    """
    ref_dev, ref_test = locked_split(reference, settings)
    dev = table[table.case_id.isin(ref_dev.case_id)].copy()
    test = table[table.case_id.isin(ref_test.case_id)].copy()
    if len(dev) + len(test) != len(table):
        raise ValueError("feature table contains exams that are not in the reference cohort")
    return dev, test


def cv_folds(dev: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Fold index for every development exam: StratifiedGroupKFold (shuffled), groups = patient."""
    fold = np.full(len(dev), -1)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for i, (_, validation) in enumerate(splitter.split(np.zeros(len(dev)), dev.y.values, dev.patient_id.values)):
        fold[validation] = i
    return fold
