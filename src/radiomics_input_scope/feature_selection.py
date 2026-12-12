"""Feature selection, fitted on training data only.

Mann-Whitney U per feature -> Benjamini-Hochberg FDR over all features of the configuration ->
per-sequence intake cap (the `cap` features with the lowest q-value among those with q <= q_max; ties
kept in feature-table order) -> greedy mRMR, difference form (relevance = ANOVA F / max F over the
capped pool; redundancy = mean |Spearman rho| with the features already selected) -> permutation
importance (random forest, 300 trees, ROC AUC, 20 repeats) on an inner patient-grouped 25% hold-out
(first split of a shuffled 4-fold StratifiedGroupKFold) -> top k.

Greedy mRMR is deterministic, so the first m features of a run with the largest m equal a run with m.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def univariate_q(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Mann-Whitney U p-values and BH q-values (non-finite p -> 1)."""
    with np.errstate(all="ignore"):
        p = mannwhitneyu(X[y == 1], X[y == 0], axis=0, alternative="two-sided").pvalue
    p = np.where(np.isfinite(p), p, 1.0)
    return p, benjamini_hochberg(p)


def capped_pool(q: np.ndarray, sequence_of: np.ndarray, q_max: float, cap: int) -> np.ndarray:
    pool: list[int] = []
    for sequence in np.unique(sequence_of):
        idx = np.where((sequence_of == sequence) & (q <= q_max))[0]
        pool += idx[np.argsort(q[idx], kind="stable")][:cap].tolist()
    return np.array(sorted(pool), int)


def mrmr(X: np.ndarray, y: np.ndarray, pool: np.ndarray, m: int) -> np.ndarray:
    if len(pool) == 0:
        return np.array([], int)
    Xp = X[:, pool]
    with np.errstate(all="ignore"):
        F, _ = f_classif(Xp, y)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0)
    relevance = F / F.max() if F.max() > 0 else np.zeros_like(F)
    with np.errstate(all="ignore"):
        R = np.abs(np.corrcoef(rankdata(Xp, axis=0), rowvar=False))
    R = np.nan_to_num(np.atleast_2d(R), nan=0.0)
    selected = [int(np.argmax(relevance))]
    redundancy_sum = R[selected[0]].copy()
    while len(selected) < min(m, len(pool)):
        score = relevance - redundancy_sum / len(selected)
        score[selected] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        redundancy_sum += R[j]
    return pool[np.array(selected)]


def rank_by_permutation_importance(X: np.ndarray, y: np.ndarray, groups: np.ndarray, features: np.ndarray,
                                   seed: int, n_trees: int = 300,
                                   n_repeats: int = 20) -> tuple[np.ndarray, np.ndarray]:
    if len(features) == 0:
        return features, np.array([])
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train, holdout = next(splitter.split(np.zeros(len(y)), y, groups))
    forest = RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=1)
    forest.fit(X[np.ix_(train, features)], y[train])
    result = permutation_importance(forest, X[np.ix_(holdout, features)], y[holdout], scoring="roc_auc",
                                    n_repeats=n_repeats, random_state=seed, n_jobs=1)
    order = np.argsort(-result.importances_mean, kind="stable")
    return features[order], result.importances_mean[order]


def stage_selection(X: np.ndarray, y: np.ndarray, groups: np.ndarray, sequence_of: np.ndarray, q_max: float,
                    cap: int, m_values: tuple[int, ...] | list[int], seed: int,
                    fs_settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """All stages up to the permutation ranking, for each mRMR breadth m.

    The final top-k signature is a prefix of `by_m[m]["ranked"]`. If no feature passes the FDR
    threshold, the lowest-q features per sequence are used and `fdr_fallback` is set.
    """
    fs_settings = fs_settings or {}
    n_trees = fs_settings.get("permutation_trees", 300)
    n_repeats = fs_settings.get("permutation_repeats", 20)
    p, q = univariate_q(X, y)
    pool = capped_pool(q, sequence_of, q_max, cap)
    fallback = len(pool) == 0
    if fallback:
        pool = capped_pool(q, sequence_of, 1.0, cap)
    full = mrmr(X, y, pool, max(m_values))
    out: dict[str, Any] = {"n_mwu_p05": int((p < 0.05).sum()), "n_fdr": int((q <= q_max).sum()),
                           "n_pool": int(len(pool)), "fdr_fallback": bool(fallback), "by_m": {}}
    for m in m_values:
        ranked, importance = rank_by_permutation_importance(X, y, groups, full[:m], seed, n_trees, n_repeats)
        out["by_m"][m] = {"mrmr": full[:m].tolist(), "ranked": ranked.tolist(), "importance": importance.tolist()}
    return out


def select_final(X: np.ndarray, y: np.ndarray, groups: np.ndarray, sequence_of: np.ndarray, q_max: float, cap: int,
                 m: int, k: int, seed: int,
                 fs_settings: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Final signature (top k feature indices) and the stage record."""
    stages = stage_selection(X, y, groups, sequence_of, q_max, cap, (m,), seed, fs_settings)
    return np.array(stages["by_m"][m]["ranked"][:k], int), stages
