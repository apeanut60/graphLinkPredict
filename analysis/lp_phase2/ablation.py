"""OCN component ablations: OCN-Orth, OCN-normalizedCN, Full OCN."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_v2.config import OCN_TRIALS
from lp_v2.ocn import OCNModel, count_parameters, fit_ocn

from .config import (
    CN_GROUPS,
    COMMUNITY_GROUPS,
    DEFAULT_SEEDS,
    PHASE1_V2_ROOT,
    PHASE2_ROOT,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
)
from .data import load_dataset
from .protocol import build_eval_candidates, score_ocn_union_context
from .train_eval import load_facebook_phase1_artifacts


VARIANTS = {
    "OCN-Orth": "orth",
    "OCN-normalizedCN": "normalized",
    "Full-OCN": "full",
}


def _select(split, variant: str, device: str):
    best = None
    best_auc = -1.0
    records = []
    for i, trial in enumerate(OCN_TRIALS):
        cfg = {**trial, "variant": variant}
        t0 = time.perf_counter()
        model = fit_ocn(split, cfg, device=device)
        elapsed = time.perf_counter() - t0
        records.append({"trial": i, "val_auc": model.val_auc, "seconds": elapsed, **cfg, "checkpoint_id": model.checkpoint_id})
        print(f"  [{variant}] trial {i} val_auc={model.val_auc:.4f} time={elapsed:.1f}s", flush=True)
        if model.val_auc > best_auc:
            best_auc = model.val_auc
            best = model
    return best, records


def run_ablation(datasets=("Facebook", "LastFM"), device: str = "cpu"):
    metric_rows = []
    cn_rows = []
    comm_rows = []
    cost_rows = []
    for dataset_name in datasets:
        dataset = load_dataset(dataset_name)
        for seed in DEFAULT_SEEDS:
            split = split_edges(dataset["n_nodes"], dataset["edges"], seed)
            features = StructuralFeatures(split.adjacency)
            cand = build_eval_candidates(split)
            out_dir = PHASE2_ROOT / "checkpoints" / dataset_name / f"seed_{seed}" / "ablation"
            out_dir.mkdir(parents=True, exist_ok=True)
            for label, variant in VARIANTS.items():
                ckpt = out_dir / f"{variant}.pt"
                t0 = time.perf_counter()
                if variant == "full":
                    if dataset_name == "Facebook":
                        model = load_facebook_phase1_artifacts(seed)["ocn"]
                    else:
                        model = OCNModel.load_checkpoint(
                            PHASE2_ROOT / "checkpoints" / dataset_name / f"seed_{seed}" / "ocn.pt",
                            split.adjacency,
                        )
                    train_seconds = 0.0
                    reused = True
                elif ckpt.exists():
                    model = OCNModel.load_checkpoint(ckpt, split.adjacency, device=device)
                    train_seconds = 0.0
                    reused = True
                else:
                    model, records = _select(split, variant, device)
                    model.save_checkpoint(ckpt)
                    pd.DataFrame(records).to_csv(out_dir / f"{variant}_trials.csv", index=False)
                    train_seconds = time.perf_counter() - t0
                    reused = False
                t1 = time.perf_counter()
                std_scores, dc_scores, _, _ = score_ocn_union_context(
                    model, cand["standard_pairs"], cand["dc_pairs"], split.n_nodes
                )
                infer_seconds = time.perf_counter() - t1
                params = count_parameters(split.n_nodes, model.config)
                cost_rows.append(
                    {
                        "dataset": dataset_name,
                        "seed": seed,
                        "variant": label,
                        "params": params,
                        "train_seconds": train_seconds,
                        "infer_seconds": infer_seconds,
                        "reused_checkpoint": reused,
                        "hiddim": model.config.get("hiddim"),
                        "best_epoch": model.best_epoch,
                    }
                )
                for setting, pairs, labels, scores in (
                    (SETTING_STANDARD, cand["standard_pairs"], cand["standard_labels"], std_scores),
                    (SETTING_DEGREE_CORRECTED, cand["dc_pairs"], cand["dc_labels"], dc_scores),
                ):
                    auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores)
                    metric_rows.append(
                        {
                            "dataset": dataset_name,
                            "split_seed": seed,
                            "setting": setting,
                            "model": label,
                            "variant": variant,
                            "auc": auc,
                            "ap": ap,
                            "n_pos": n_pos,
                            "n_neg": n_neg,
                        }
                    )
                    cn = features.common_neighbors(pairs)
                    cn_group = assign_cn_groups(cn)
                    if dataset_name == "Facebook":
                        communities = np.load(PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}" / "louvain_labels.npy")
                    else:
                        communities = np.load(PHASE2_ROOT / "checkpoints" / dataset_name / f"seed_{seed}" / "louvain_labels.npy")
                    same = communities[pairs[:, 0]] == communities[pairs[:, 1]]
                    comm = np.where(same, "intra", "inter")
                    for group in CN_GROUPS:
                        mask = cn_group == group
                        g_auc, g_ap, g_pos, g_neg = safe_auc_ap(labels[mask], scores[mask]) if mask.any() else (np.nan, np.nan, 0, 0)
                        cn_rows.append(
                            {
                                "dataset": dataset_name,
                                "seed": seed,
                                "setting": setting,
                                "variant": label,
                                "cn_group": group,
                                "auc": g_auc,
                                "ap": g_ap,
                                "n_pos": g_pos,
                                "n_neg": g_neg,
                            }
                        )
                    for group in COMMUNITY_GROUPS:
                        mask = comm == group
                        g_auc, g_ap, g_pos, g_neg = safe_auc_ap(labels[mask], scores[mask]) if mask.any() else (np.nan, np.nan, 0, 0)
                        comm_rows.append(
                            {
                                "dataset": dataset_name,
                                "seed": seed,
                                "setting": setting,
                                "variant": label,
                                "community_group": group,
                                "auc": g_auc,
                                "ap": g_ap,
                                "n_pos": g_pos,
                                "n_neg": g_neg,
                            }
                        )
                pred = pd.DataFrame(
                    {
                        "source": cand["standard_pairs"][:, 0],
                        "target": cand["standard_pairs"][:, 1],
                        "label": cand["standard_labels"],
                        "score": std_scores,
                    }
                )
                pred.to_csv(PHASE2_ROOT / "ocn_ablation" / f"{dataset_name}_{label}_standard_seed_{seed}.csv.gz", index=False, compression="gzip")
    metrics = pd.DataFrame(metric_rows)
    cn = pd.DataFrame(cn_rows)
    comm = pd.DataFrame(comm_rows)
    cost = pd.DataFrame(cost_rows)
    out = PHASE2_ROOT / "ocn_ablation"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "ocn_ablation_metrics.csv", index=False)
    cn.to_csv(out / "ocn_ablation_cn_groups.csv", index=False)
    comm.to_csv(out / "ocn_ablation_community_groups.csv", index=False)
    cost.to_csv(out / "ocn_ablation_cost.csv", index=False)
    return metrics, cn, comm, cost
