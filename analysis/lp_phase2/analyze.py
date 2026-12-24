"""Cross-dataset metrics, Top-K checks, structural profiles, and CN/community tables."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from lp_analysis.community import community_group, detect_communities
from lp_analysis.data import pair_keys, split_edges
from lp_analysis.features import StructuralFeatures
from lp_analysis.metrics import assign_cn_groups, mean_std, overlap_at_k, safe_auc_ap, topk_indices

from .config import (
    CN_GROUPS,
    COMMUNITY_GROUPS,
    DEFAULT_SEEDS,
    MAIN_MODELS,
    PHASE1_V2_ROOT,
    PHASE2_ROOT,
    PROFILE_MODELS,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
    TOPK_VALUES,
)
from .data import load_dataset


def _cn_col(wide: pd.DataFrame) -> str:
    return "CN_count" if "CN_count" in wide.columns else "cn"


def load_wide(dataset: str, setting: str, seed: int) -> pd.DataFrame:
    key = "standard" if setting == SETTING_STANDARD else "degree_corrected"
    path = PHASE2_ROOT / "predictions" / dataset / f"{key}_wide_seed_{seed}.csv.gz"
    wide = pd.read_csv(path)
    if "cn_group" not in wide.columns:
        wide["cn_group"] = assign_cn_groups(wide[_cn_col(wide)])
    if "community_group" not in wide.columns:
        if dataset == "Facebook":
            labels = np.load(PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}" / "louvain_labels.npy")
        else:
            labels = np.load(PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}" / "louvain_labels.npy")
        edges = wide[["source", "target"]].to_numpy()
        wide["community_group"] = community_group(labels, edges)
    return wide


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, part in metrics.groupby(["dataset", "setting", "model", "variant"], sort=False):
        auc_mean, auc_std = mean_std(part["auc"])
        ap_mean, ap_std = mean_std(part["ap"])
        rows.append(
            {
                "dataset": keys[0],
                "setting": keys[1],
                "model": keys[2],
                "variant": keys[3],
                "auc_mean": auc_mean,
                "auc_std": auc_std,
                "ap_mean": ap_mean,
                "ap_std": ap_std,
                "n_seeds": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def paired_deltas(metrics: pd.DataFrame, baseline: str = "RA") -> pd.DataFrame:
    rows = []
    main = metrics[metrics.variant.isin(["main", "union"])]
    for (dataset, setting, seed), part in main.groupby(["dataset", "setting", "split_seed"]):
        base = part.loc[part.model == baseline]
        if base.empty:
            continue
        base_auc = float(base.auc.iloc[0])
        for _, row in part.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "split_seed": seed,
                    "model": row.model,
                    "baseline": baseline,
                    "auc": row.auc,
                    "baseline_auc": base_auc,
                    "delta_auc": float(row.auc - base_auc),
                }
            )
    return pd.DataFrame(rows)


def ranking_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main = summary[summary.variant.isin(["main", "union"])]
    for (dataset, setting), part in main.groupby(["dataset", "setting"]):
        ordered = part.sort_values("auc_mean", ascending=False).reset_index(drop=True)
        for rank, row in ordered.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "rank": int(rank + 1),
                    "model": row.model,
                    "auc_mean": row.auc_mean,
                    "auc_std": row.auc_std,
                    "ap_mean": row.ap_mean,
                }
            )
    return pd.DataFrame(rows)


def topk_checks_and_metrics(datasets=("Facebook", "LastFM")):
    metric_rows = []
    overlap_rows = []
    check_rows = []
    unique_rows = []
    for dataset in datasets:
        n_nodes = load_dataset(dataset)["n_nodes"]
        for seed in DEFAULT_SEEDS:
            for setting in (SETTING_STANDARD, SETTING_DEGREE_CORRECTED):
                wide = load_wide(dataset, setting, seed)
                keys = pair_keys(wide[["source", "target"]].to_numpy(), n_nodes)
                check_rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "setting": setting,
                        "n_candidates": int(len(wide)),
                        "n_unique_pairs": int(len(np.unique(keys))),
                        "canonical": bool((wide.source < wide.target).all()),
                        "duplicate_pairs": int(wide.duplicated(["source", "target"]).sum()),
                        "label_pos": int((wide.label == 1).sum()),
                        "label_neg": int((wide.label == 0).sum()),
                        "finite_scores": bool(np.isfinite(wide[MAIN_MODELS].to_numpy()).all()),
                    }
                )
                sources = wide.source.to_numpy()
                targets = wide.target.to_numpy()
                labels = wide.label.to_numpy()
                top_sets = {}
                correct_sets = {}
                for model in MAIN_MODELS:
                    scores = wide[model].to_numpy(dtype=float)
                    n_ties = int(pd.Series(scores).duplicated().sum())
                    for k in TOPK_VALUES:
                        idx, k_used = topk_indices(scores, sources, targets, k)
                        selected = wide.iloc[idx]
                        n_correct = int((selected.label == 1).sum())
                        precision = n_correct / k_used
                        recall = n_correct / max(1, int((labels == 1).sum()))
                        metric_rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "model": model,
                                "k": k_used,
                                "precision": precision,
                                "recall": recall,
                                "n_correct": n_correct,
                                "saturated": bool(precision >= 0.99),
                                "n_tied_scores": n_ties,
                            }
                        )
                        top_sets[(model, k_used)] = set(keys[idx].tolist())
                        correct_sets[(model, k_used)] = set(keys[idx][selected.label.to_numpy() == 1].tolist())
                for k in TOPK_VALUES:
                    k_used = min(k, len(wide))
                    for i, a in enumerate(PROFILE_MODELS):
                        for b in PROFILE_MODELS[i + 1 :]:
                            inter = top_sets[(a, k_used)] & top_sets[(b, k_used)]
                            union = top_sets[(a, k_used)] | top_sets[(b, k_used)]
                            c_inter = correct_sets[(a, k_used)] & correct_sets[(b, k_used)]
                            c_union = correct_sets[(a, k_used)] | correct_sets[(b, k_used)]
                            overlap_rows.append(
                                {
                                    "dataset": dataset,
                                    "seed": seed,
                                    "setting": setting,
                                    "k": k_used,
                                    "model_a": a,
                                    "model_b": b,
                                    "overlap": len(inter) / k_used,
                                    "correct_jaccard": (len(c_inter) / len(c_union)) if c_union else np.nan,
                                    "unique_correct_a": len(correct_sets[(a, k_used)] - correct_sets[(b, k_used)]),
                                    "unique_correct_b": len(correct_sets[(b, k_used)] - correct_sets[(a, k_used)]),
                                }
                            )
                    for model in PROFILE_MODELS:
                        others = set().union(*[correct_sets[(m, k_used)] for m in PROFILE_MODELS if m != model])
                        unique = correct_sets[(model, k_used)] - others
                        unique_rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "k": k_used,
                                "model": model,
                                "n_correct": len(correct_sets[(model, k_used)]),
                                "n_unique_correct": len(unique),
                            }
                        )
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(overlap_rows),
        pd.DataFrame(check_rows),
        pd.DataFrame(unique_rows),
    )


def _structure_graph(dataset: str, seed: int):
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    graph = nx.Graph()
    graph.add_nodes_from(range(split.n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in split.structure_edges)
    if dataset == "Facebook":
        labels = np.load(PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}" / "louvain_labels.npy")
    else:
        labels = np.load(PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}" / "louvain_labels.npy")
    features = StructuralFeatures(split.adjacency)
    return split, graph, labels, features


def _pair_distance(graph: nx.Graph, u: int, v: int):
    try:
        return int(nx.shortest_path_length(graph, u, v))
    except nx.NetworkXNoPath:
        return np.nan


def structural_profiles(datasets=("Facebook", "LastFM"), k: int = 100):
    profile_rows = []
    unique_rows = []
    for dataset in datasets:
        n_nodes = load_dataset(dataset)["n_nodes"]
        for seed in DEFAULT_SEEDS:
            split, graph, labels, features = _structure_graph(dataset, seed)
            for setting in (SETTING_STANDARD, SETTING_DEGREE_CORRECTED):
                wide = load_wide(dataset, setting, seed)
                keys = pair_keys(wide[["source", "target"]].to_numpy(), n_nodes)
                correct = {}
                selected = {}
                for model in PROFILE_MODELS:
                    idx, k_used = topk_indices(wide[model].to_numpy(), wide.source.to_numpy(), wide.target.to_numpy(), k)
                    selected[model] = wide.iloc[idx].copy()
                    correct[model] = set(keys[idx][wide.iloc[idx].label.to_numpy() == 1].tolist())
                for model in PROFILE_MODELS:
                    part = selected[model]
                    feats = _profile_frame(part, graph, labels, features, split.degrees)
                    feats["dataset"] = dataset
                    feats["seed"] = seed
                    feats["setting"] = setting
                    feats["model"] = model
                    feats["k"] = k
                    feats["subset"] = "topk"
                    profile_rows.append(feats)
                    others = set().union(*[correct[m] for m in PROFILE_MODELS if m != model])
                    unique_keys = correct[model] - others
                    if unique_keys:
                        mask = pair_keys(part[["source", "target"]].to_numpy(), n_nodes)
                        uniq = part.loc[np.isin(mask, list(unique_keys))]
                        ufeats = _profile_frame(uniq, graph, labels, features, split.degrees)
                        ufeats["dataset"] = dataset
                        ufeats["seed"] = seed
                        ufeats["setting"] = setting
                        ufeats["model"] = model
                        ufeats["k"] = k
                        ufeats["subset"] = "unique_correct"
                        unique_rows.append(ufeats)
    profiles = pd.concat(profile_rows, ignore_index=True) if profile_rows else pd.DataFrame()
    uniques = pd.concat(unique_rows, ignore_index=True) if unique_rows else pd.DataFrame()
    return profiles, uniques


def _profile_frame(part, graph, labels, features, degrees):
    edges = part[["source", "target"]].to_numpy(dtype=np.int64)
    feat = features.transform(edges)
    dist = [_pair_distance(graph, int(u), int(v)) for u, v in edges]
    du = degrees[edges[:, 0]].astype(float)
    dv = degrees[edges[:, 1]].astype(float)
    ratio = np.divide(np.maximum(du, dv), np.maximum(1.0, np.minimum(du, dv)))
    return pd.DataFrame(
        {
            "source": edges[:, 0],
            "target": edges[:, 1],
            "label": part.label.to_numpy(),
            "CN": feat["CN"].to_numpy(),
            "RA": feat["RA"].to_numpy(),
            "L3-norm": feat["L3-norm"].to_numpy(),
            "degree_u": du,
            "degree_v": dv,
            "degree_diff": np.abs(du - dv),
            "degree_ratio": ratio,
            "same_community": labels[edges[:, 0]] == labels[edges[:, 1]],
            "shortest_path": dist,
            "unreachable": [np.isnan(x) for x in dist],
            "low_degree_endpoint": (du <= 1) | (dv <= 1),
            "isolate_endpoint": (du == 0) | (dv == 0),
        }
    )


def group_metrics(datasets=("Facebook", "LastFM")):
    cn_rows = []
    comm_rows = []
    cross_rows = []
    count_rows = []
    for dataset in datasets:
        for seed in DEFAULT_SEEDS:
            for setting in (SETTING_STANDARD, SETTING_DEGREE_CORRECTED):
                wide = load_wide(dataset, setting, seed)
                for cn_group in CN_GROUPS:
                    for comm in COMMUNITY_GROUPS:
                        mask = (wide.cn_group == cn_group) & (wide.community_group == comm)
                        subset = wide.loc[mask]
                        n_pos = int((subset.label == 1).sum())
                        n_neg = int((subset.label == 0).sum())
                        count_rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "cn_group": cn_group,
                                "community_group": comm,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                            }
                        )
                        for model in MAIN_MODELS:
                            auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if len(subset) else (np.nan, np.nan, 0, 0)
                            cross_rows.append(
                                {
                                    "dataset": dataset,
                                    "seed": seed,
                                    "setting": setting,
                                    "cn_group": cn_group,
                                    "community_group": comm,
                                    "model": model,
                                    "auc": auc,
                                    "ap": ap,
                                    "n_pos": n_pos,
                                    "n_neg": n_neg,
                                    "metric_defined": bool(np.isfinite(auc)),
                                }
                            )
                for cn_group in CN_GROUPS:
                    subset = wide.loc[wide.cn_group == cn_group]
                    n_pos = int((subset.label == 1).sum())
                    n_neg = int((subset.label == 0).sum())
                    for model in MAIN_MODELS:
                        auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if len(subset) else (np.nan, np.nan, 0, 0)
                        cn_rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "cn_group": cn_group,
                                "model": model,
                                "auc": auc,
                                "ap": ap,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                            }
                        )
                for comm in COMMUNITY_GROUPS:
                    subset = wide.loc[wide.community_group == comm]
                    n_pos = int((subset.label == 1).sum())
                    n_neg = int((subset.label == 0).sum())
                    for model in MAIN_MODELS:
                        auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if len(subset) else (np.nan, np.nan, 0, 0)
                        comm_rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "community_group": comm,
                                "model": model,
                                "auc": auc,
                                "ap": ap,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                            }
                        )
    return pd.DataFrame(cn_rows), pd.DataFrame(comm_rows), pd.DataFrame(cross_rows), pd.DataFrame(count_rows)
