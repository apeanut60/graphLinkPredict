"""CN-group AUC decomposition with Mann-Whitney reconstruction checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import CN_GROUPS, DECOMP_MODELS, ORIGINAL_SEEDS, PHASE3_ROOT


def _group_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan
    labels = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    return float(roc_auc_score(labels, scores))


def decompose_auc(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> dict:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    pos_n = int((labels == 1).sum())
    neg_n = int((labels == 0).sum())
    cells = []
    recon = 0.0
    weight_sum = 0.0
    within_w = 0.0
    between_w = 0.0
    within_contrib = 0.0
    between_contrib = 0.0
    within_auc_num = 0.0
    between_auc_num = 0.0
    for i in CN_GROUPS:
        pos_mask = (labels == 1) & (groups == i)
        n_pos = int(pos_mask.sum())
        for j in CN_GROUPS:
            neg_mask = (labels == 0) & (groups == j)
            n_neg = int(neg_mask.sum())
            weight = (n_pos / pos_n) * (n_neg / neg_n) if pos_n and neg_n else 0.0
            auc = _group_auc(scores[pos_mask], scores[neg_mask])
            contrib = weight * (auc - 0.5) if np.isfinite(auc) else 0.0
            weighted = weight * auc if np.isfinite(auc) else 0.0
            cells.append(
                {
                    "pos_group": i,
                    "neg_group": j,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "weight": weight,
                    "auc": auc,
                    "weighted_auc": weighted,
                    "excess_contribution": contrib,
                    "same_group": i == j,
                }
            )
            weight_sum += weight
            if np.isfinite(auc):
                recon += weighted
            if i == j:
                within_w += weight
                within_contrib += contrib
                if np.isfinite(auc):
                    within_auc_num += weight * auc
            else:
                between_w += weight
                between_contrib += contrib
                if np.isfinite(auc):
                    between_auc_num += weight * auc
    direct = float(roc_auc_score(labels, scores)) if pos_n and neg_n else np.nan
    return {
        "cells": cells,
        "direct_auc": direct,
        "reconstructed_auc": recon,
        "abs_error": abs(direct - recon) if np.isfinite(direct) else np.nan,
        "weight_sum": weight_sum,
        "within_weight": within_w,
        "between_weight": between_w,
        "within_auc": within_auc_num / within_w if within_w else np.nan,
        "between_auc": between_auc_num / between_w if between_w else np.nan,
        "within_excess": within_contrib,
        "between_excess": between_contrib,
    }


def run_decomposition(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS, context_id="context_b"):
    cell_rows = []
    summary_rows = []
    for dataset in datasets:
        for seed in seeds:
            pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
            for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                path = pred_dir / f"{setting}_{context_id}.csv.gz"
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                for model in DECOMP_MODELS:
                    result = decompose_auc(frame["label"].to_numpy(), frame[model].to_numpy(), frame["cn_group"].to_numpy())
                    for cell in result["cells"]:
                        cell_rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "setting": setting,
                                "model": model,
                                **cell,
                            }
                        )
                    summary_rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "setting": setting,
                            "model": model,
                            "direct_auc": result["direct_auc"],
                            "reconstructed_auc": result["reconstructed_auc"],
                            "abs_error": result["abs_error"],
                            "weight_sum": result["weight_sum"],
                            "within_weight": result["within_weight"],
                            "between_weight": result["between_weight"],
                            "within_auc": result["within_auc"],
                            "between_auc": result["between_auc"],
                            "within_excess": result["within_excess"],
                            "between_excess": result["between_excess"],
                        }
                    )
    cells = pd.DataFrame(cell_rows)
    summary = pd.DataFrame(summary_rows)
    out = PHASE3_ROOT / "auc_decomposition"
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "auc_decomposition_cells.csv", index=False)
    summary.to_csv(out / "auc_decomposition_summary.csv", index=False)
    return cells, summary
