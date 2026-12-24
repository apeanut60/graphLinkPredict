"""Evaluate the 2x2 OCN ablation under the final frozen context."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_v2.ocn import OCNModel, count_parameters

from .candidates import load_frozen
from .config import MIN_GROUP_NEG, MIN_GROUP_POS, OCN_VARIANTS, ORIGINAL_SEEDS, PHASE3_ROOT
from .evaluate import setting_candidates
from .load import load_split_bundle, phase3_seed_dir
from .ocn_context import score_in_context


def evaluate_factorial(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS):
    rows = []
    cn_rows = []
    cost_rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            cand = setting_candidates(split, frozen)
            context = cand["test_union"]
            seed_dir = phase3_seed_dir(dataset, seed)
            for name, variant in OCN_VARIANTS.items():
                path = seed_dir / ("ocn_full.pt" if variant == "full" else f"ocn_{variant}.pt")
                if variant == "full" and not path.exists():
                    path = seed_dir / "ocn.pt"
                if not path.exists():
                    continue
                model = OCNModel.load_checkpoint(path, split.adjacency)
                cost_rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "model": name,
                        "parameters": count_parameters(split.n_nodes, model.config),
                        "hiddim": model.config.get("hiddim"),
                        "val_auc": model.val_auc,
                        "context_size": int(len(context)),
                    }
                )
                for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                    pairs, labels = cand[setting]
                    scores = score_in_context(model, context, pairs)
                    auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores)
                    rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "model": name,
                            "variant": variant,
                            "setting": setting,
                            "auc": auc,
                            "ap": ap,
                            "n_pos": n_pos,
                            "n_neg": n_neg,
                            "checkpoint_id": model.checkpoint_id,
                            "context_id": "context_b",
                        }
                    )
                    groups = assign_cn_groups(features.common_neighbors(pairs))
                    for group in ("CN=0", "CN=1-2", "CN>=3"):
                        mask = groups == group
                        g_auc, g_ap, g_pos, g_neg = safe_auc_ap(labels[mask], scores[mask])
                        if g_pos < MIN_GROUP_POS or g_neg < MIN_GROUP_NEG:
                            g_auc, g_ap = np.nan, np.nan
                        cn_rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "model": name,
                                "setting": setting,
                                "cn_group": group,
                                "auc": g_auc,
                                "ap": g_ap,
                                "n_pos": g_pos,
                                "n_neg": g_neg,
                            }
                        )
    ablation = pd.DataFrame(rows)
    effects = []
    interactions = []
    if not ablation.empty:
        for (dataset, seed, setting), sub in ablation.groupby(["dataset", "split_seed", "setting"]):
            scores = {row.model: row.auc for row in sub.itertuples()}
            if not all(k in scores and np.isfinite(scores[k]) for k in OCN_VARIANTS):
                continue
            s00 = scores["OCN-Base"]
            s10 = scores["OCN-Orth"]
            s01 = scores["OCN-normalizedCN"]
            s11 = scores["Full-OCN"]
            rec = {
                "dataset": dataset,
                "split_seed": seed,
                "setting": setting,
                "S00": s00,
                "S10": s10,
                "S01": s01,
                "S11": s11,
                "delta_O_given_N0": s10 - s00,
                "delta_O_given_N1": s11 - s01,
                "delta_N_given_O0": s01 - s00,
                "delta_N_given_O1": s11 - s10,
                "interaction": s11 - s10 - s01 + s00,
            }
            effects.append(rec)
            interactions.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "setting": setting,
                    "interaction": rec["interaction"],
                }
            )
    out = PHASE3_ROOT / "ocn_factorial"
    out.mkdir(parents=True, exist_ok=True)
    ablation.to_csv(out / "ocn_factorial_ablation.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "ocn_component_effects.csv", index=False)
    pd.DataFrame(interactions).to_csv(out / "ocn_component_interactions.csv", index=False)
    pd.DataFrame(cn_rows).to_csv(out / "ocn_factorial_cn_groups.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out / "ocn_factorial_cost.csv", index=False)
    return ablation, pd.DataFrame(effects)
