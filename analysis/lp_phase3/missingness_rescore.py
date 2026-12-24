"""Rescore Round-2 missingness OCN checkpoints under Context B without mixing protocols."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.data import adjacency_from_edges, split_edges, stack_labeled
from lp_analysis.metrics import safe_auc_ap
from lp_phase2.data import load_dataset
from lp_phase2.missingness import sample_node_centric, sample_uniform
from lp_v2.ocn import OCNModel

from .candidates import load_frozen
from .config import ORIGINAL_SEEDS, PHASE2_ROOT, PHASE3_ROOT
from .load import load_historical_models, load_split_bundle
from .ocn_context import score_in_context


def rescore_missingness_ocn():
    rows = []
    for dataset in ("Facebook", "LastFM"):
        for seed in ORIGINAL_SEEDS:
            _, split, _ = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            context = frozen["payload"]["test_union"]
            std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
            full_model = load_historical_models(dataset, seed, split)["ocn_historical"]
            full_scores = score_in_context(full_model, context, std_pairs)
            full_auc, full_ap, _, _ = safe_auc_ap(std_labels, full_scores)
            for condition in ("uniform", "node_centric"):
                path = PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}" / "missingness" / condition / "ocn.pt"
                if not path.exists() and dataset == "Facebook":
                    path = PHASE2_ROOT / "checkpoints" / "Facebook" / f"seed_{seed}" / "missingness" / condition / "ocn.pt"
                if not path.exists():
                    continue
                reduced = reconstruct_missing_adjacency(dataset, seed, condition)
                model = OCNModel.load_checkpoint(path, reduced)
                scores = score_in_context(model, context, std_pairs)
                auc, ap, _, _ = safe_auc_ap(std_labels, scores)
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "condition": condition,
                        "protocol": "historical_checkpoint_context_b",
                        "full_auc": full_auc,
                        "missing_auc": auc,
                        "auc_drop": full_auc - auc,
                        "full_ap": full_ap,
                        "missing_ap": ap,
                    }
                )
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "missingness_ocn_context_b_rescore.csv", index=False)
    return frame


def reconstruct_missing_adjacency(dataset: str, seed: int, condition: str):
    data = load_dataset(dataset)
    base = split_edges(data["n_nodes"], data["edges"], seed)
    n_keep = int(round(0.75 * len(base.structure_edges)))
    if condition == "uniform":
        kept = sample_uniform(base.structure_edges, n_keep, np.random.default_rng(seed + 101))
    else:
        kept, _, _, _ = sample_node_centric(base.structure_edges, base.n_nodes, n_keep, np.random.default_rng(seed + 202))
    return adjacency_from_edges(base.n_nodes, kept)
