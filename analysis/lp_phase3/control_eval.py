"""Evaluate train-negative control checkpoints on frozen test protocols."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.metrics import safe_auc_ap
from lp_v2.refined_gae import RefinedGAEModel

from .candidates import load_frozen
from .config import ORIGINAL_SEEDS, PHASE3_ROOT
from .evaluate import setting_candidates
from .load import load_split_bundle, phase3_seed_dir


def evaluate_train_controls(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS):
    rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            cand = setting_candidates(split, frozen)
            seed_dir = phase3_seed_dir(dataset, seed) / "train_neg_controls"
            for sampling in ("standard", "degree_corrected", "degree_matched"):
                gae = np.load(seed_dir / f"gae_{sampling}.npz")
                refined = RefinedGAEModel.load_checkpoint(seed_dir / f"refined_{sampling}.pt", split.adjacency)
                gae_emb = gae["emb"]
                for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                    pairs, labels = cand[setting]
                    gae_scores = (gae_emb[pairs[:, 0]] * gae_emb[pairs[:, 1]]).sum(1)
                    refined_scores = refined.predict(pairs)
                    for model, scores in (("GAE-dot", gae_scores), ("Refined-GAE-adapted", refined_scores)):
                        auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores)
                        rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "model": model,
                                "training_sampling": sampling,
                                "setting": setting,
                                "auc": auc,
                                "ap": ap,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                            }
                        )
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "refined_gae_diagnostics"
    frame.to_csv(out / "train_test_sampling_matrix.csv", index=False)
    return frame
