"""Local ranking metrics with average-rank tie handling."""

from __future__ import annotations

import numpy as np


def average_rank_of_positive(pos_score: float, neg_scores: np.ndarray) -> float:
    """Return the average rank of the positive among {positive} U negatives.

    Rank 1 is best. Ties receive the average of the occupied ranks.
    """
    scores = np.concatenate([[pos_score], np.asarray(neg_scores, dtype=float)])
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = 0.5 * ((i + 1) + (j + 1))
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return float(ranks[0])


def pairwise_accuracy(pos_score: float, neg_scores: np.ndarray) -> float:
    neg_scores = np.asarray(neg_scores, dtype=float)
    if len(neg_scores) == 0:
        return np.nan
    wins = np.sum(pos_score > neg_scores) + 0.5 * np.sum(pos_score == neg_scores)
    return float(wins / len(neg_scores))


def hits_at_k(rank: float, k: int) -> float:
    return float(rank <= k)


def local_ranking_metrics(pos_scores: np.ndarray, neg_score_lists: list[np.ndarray]) -> dict:
    ranks = []
    pair_acc = []
    hits1 = []
    hits3 = []
    hits10 = []
    n_with_10 = 0
    for pos, negs in zip(pos_scores, neg_score_lists):
        if len(negs) == 0:
            continue
        rank = average_rank_of_positive(float(pos), negs)
        ranks.append(rank)
        pair_acc.append(pairwise_accuracy(float(pos), negs))
        hits1.append(hits_at_k(rank, 1))
        if len(negs) >= 2:
            hits3.append(hits_at_k(rank, 3))
        if len(negs) >= 9:
            hits10.append(hits_at_k(rank, 10))
            n_with_10 += 1
    return {
        "n_queries": int(len(ranks)),
        "pairwise_accuracy": float(np.mean(pair_acc)) if pair_acc else np.nan,
        "mrr": float(np.mean(1.0 / np.asarray(ranks))) if ranks else np.nan,
        "hits@1": float(np.mean(hits1)) if hits1 else np.nan,
        "hits@3": float(np.mean(hits3)) if hits3 else np.nan,
        "hits@10": float(np.mean(hits10)) if hits10 else np.nan,
        "n_queries_hits10": n_with_10,
    }
