"""Evaluate seed-extension checkpoints trained under the phase-3 protocol."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.community import community_group
from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_v2.legacy import load_legacy_checkpoint, score_legacy
from lp_v2.node2vec import Node2VecModel
from lp_v2.ocn import OCNModel
from lp_v2.refined_gae import RefinedGAEModel

from .candidates import load_frozen
from .config import MAIN_MODELS, PHASE3_ROOT
from .evaluate import setting_candidates
from .load import load_split_bundle, phase3_seed_dir
from .ocn_context import score_in_context


HEURISTICS = ["PA", "CN", "RA", "L3", "L3-norm", "Katz"]


def evaluate_phase3_seed(dataset: str, seed: int) -> pd.DataFrame:
    _, split, features = load_split_bundle(dataset, seed)
    seed_dir = phase3_seed_dir(dataset, seed)
    models = {
        "legacy": load_legacy_checkpoint(seed_dir / "legacy.pkl"),
        "node2vec": Node2VecModel.load_checkpoint(seed_dir / "node2vec.pkl"),
        "refined": RefinedGAEModel.load_checkpoint(seed_dir / "refined_gae.pt", split.adjacency),
    }
    ocn = OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency)
    frozen = load_frozen(dataset, seed)
    cand = setting_candidates(split, frozen)
    context = cand["test_union"]
    communities = np.load(seed_dir / "louvain_labels.npy")
    rows = []
    pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
        pairs, labels = cand[setting]
        feat = features.transform(pairs)
        scores = {name: feat[name].to_numpy(dtype=float) for name in HEURISTICS}
        scores.update(score_legacy(models["legacy"], features, pairs))
        scores["node2vec"] = models["node2vec"].predict(pairs)
        scores["Refined-GAE-adapted"] = models["refined"].predict(pairs)
        scores["OCN"] = score_in_context(ocn, context, pairs)
        cn = features.common_neighbors(pairs)
        frame = pd.DataFrame(
            {
                "dataset": dataset,
                "split_seed": seed,
                "evaluation_setting": setting,
                "source": pairs[:, 0],
                "target": pairs[:, 1],
                "label": labels,
                "CN_count": cn,
                "cn_group": assign_cn_groups(cn),
                "community_group": community_group(communities, pairs),
                "checkpoint_id": ocn.checkpoint_id,
                "context_id": "context_b",
                "candidate_set_id": f"{dataset}_seed{seed}_{setting}",
                "training_sampling": "standard",
                "variant": "main",
            }
        )
        for model in MAIN_MODELS:
            frame[model] = scores[model]
            auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores[model])
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "setting": setting,
                    "model": model,
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "context_id": "context_b",
                    "checkpoint_id": ocn.checkpoint_id if model == "OCN" else model,
                }
            )
        frame.to_csv(pred_dir / f"{setting}_context_b.csv.gz", index=False)
    return pd.DataFrame(rows)
