"""Evaluation helpers with explicit handling of single-class groups and Top-K ties."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_auc_ap(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan, n_pos, n_neg
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores)), n_pos, n_neg


def evaluate_score_table(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        auc, ap, n_pos, n_neg = safe_auc_ap(frame["label"], frame[model])
        rows.append(
            {
                "model": model,
                "auc": auc,
                "ap": ap,
                "n_pos": n_pos,
                "n_neg": n_neg,
            }
        )
    return pd.DataFrame(rows)


def cn_group_name(cn_value: int) -> str:
    if cn_value <= 0:
        return "CN=0"
    if cn_value <= 2:
        return "CN=1-2"
    return "CN>=3"


def assign_cn_groups(cn_values) -> np.ndarray:
    cn_values = np.asarray(cn_values, dtype=int)
    out = np.empty(len(cn_values), dtype=object)
    out[cn_values <= 0] = "CN=0"
    out[(cn_values >= 1) & (cn_values <= 2)] = "CN=1-2"
    out[cn_values >= 3] = "CN>=3"
    return out


def topk_indices(scores, sources, targets, k: int) -> tuple[np.ndarray, int]:
    """Return indices of Top-K pairs.

    Ties are broken by source, then target, both ascending. If fewer than K
    candidates exist, the feasible K is returned and must be recorded by callers.
    """
    scores = np.asarray(scores, dtype=float)
    sources = np.asarray(sources)
    targets = np.asarray(targets)
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=int), 0
    k_used = min(int(k), n)
    order = np.lexsort((targets, sources, -scores))
    return order[:k_used], k_used


def overlap_at_k(index_a: np.ndarray, index_b: np.ndarray, k_used: int) -> float:
    if k_used <= 0:
        return np.nan
    return float(len(set(index_a.tolist()) & set(index_b.tolist())) / k_used)


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), np.nan
    return float(arr.mean()), float(arr.std(ddof=1))
