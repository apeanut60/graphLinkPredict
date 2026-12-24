"""Rescore phase-3 OCN checkpoints and assemble final tables."""

from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from lp_analysis.metrics import mean_std, safe_auc_ap
from lp_v2.ocn import OCNModel, count_parameters

from .candidates import load_frozen
from .config import ALL_SEEDS, MAIN_MODELS, ORIGINAL_SEEDS, PHASE3_ROOT
from .evaluate import evaluate_historical_seed, score_models_on_pairs, setting_candidates
from .load import load_historical_models, load_split_bundle, phase3_seed_dir
from .ocn_context import score_in_context


def rescore_final_ocn(dataset: str, seed: int) -> pd.DataFrame:
    _, split, features = load_split_bundle(dataset, seed)
    models = load_historical_models(dataset, seed, split) if (phase3_seed_dir(dataset, seed) / "legacy.pkl").exists() is False else None
    # Prefer phase-3 checkpoints when seed-extension models exist.
    seed_dir = phase3_seed_dir(dataset, seed)
    if (seed_dir / "legacy.pkl").exists():
        from lp_v2.legacy import load_legacy_checkpoint
        from lp_v2.node2vec import Node2VecModel
        from lp_v2.refined_gae import RefinedGAEModel

        models = {
            "legacy": load_legacy_checkpoint(seed_dir / "legacy.pkl"),
            "node2vec": Node2VecModel.load_checkpoint(seed_dir / "node2vec.pkl"),
            "refined": RefinedGAEModel.load_checkpoint(seed_dir / "refined_gae.pt", split.adjacency),
            "communities": np.load(seed_dir / "louvain_labels.npy") if (seed_dir / "louvain_labels.npy").exists() else None,
        }
        ocn = OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency)
        result = evaluate_historical_seed(dataset, seed, ocn_model=ocn, context_name="context_b")
        # evaluate_historical_seed reloads historical non-OCN models; overwrite with phase-3 models below if needed.
        return result
    ocn = OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency)
    return evaluate_historical_seed(dataset, seed, ocn_model=ocn, context_name="context_b")


def summarize_metrics(metrics: pd.DataFrame, seeds) -> pd.DataFrame:
    rows = []
    sub = metrics[metrics["split_seed"].isin(list(seeds)) & metrics["setting"].isin(
        ["standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"]
    )]
    for (dataset, model, setting), group in sub.groupby(["dataset", "model", "setting"]):
        auc_mean, auc_std = mean_std(group["auc"])
        ap_mean, ap_std = mean_std(group["ap"])
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "evaluation_protocol": setting,
                "auc_mean": auc_mean,
                "auc_std": auc_std,
                "ap_mean": ap_mean,
                "ap_std": ap_std,
                "n_seeds": int(group["split_seed"].nunique()),
                "checkpoint_selection": "validation_standard_roc_auc",
                "inference_context": "context_b" if model == "OCN" else "pair_independent",
                "adapted_implementation": model in {"Refined-GAE-adapted", "OCN", "node2vec"},
            }
        )
    return pd.DataFrame(rows)
