"""Post-process frozen predictions into CN groups, local ranking, and paired seed statistics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lp_analysis.data import pair_keys
from lp_analysis.metrics import assign_cn_groups, mean_std, safe_auc_ap

from .candidates import load_frozen
from .config import (
    ALL_SEEDS,
    EXTRA_SEEDS,
    HARD_MODELS,
    MAIN_MODELS,
    MIN_GROUP_NEG,
    MIN_GROUP_POS,
    ORIGINAL_SEEDS,
    PHASE3_ROOT,
    SEED_EXTENSION_MODELS,
)
from .load import load_split_bundle
from .metrics_local import local_ranking_metrics


SETTINGS = ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path")


def cn_groups_from_predictions(dataset: str, seed: int) -> pd.DataFrame:
    rows = []
    pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
    for setting in SETTINGS:
        path = pred_dir / f"{setting}_context_b.csv.gz"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        groups = frame["cn_group"] if "cn_group" in frame.columns else assign_cn_groups(frame["CN_count"].to_numpy())
        labels = frame["label"].to_numpy()
        for model in MAIN_MODELS:
            if model not in frame.columns:
                continue
            scores = frame[model].to_numpy()
            for group in ("CN=0", "CN=1-2", "CN>=3"):
                mask = groups == group
                auc, ap, n_pos, n_neg = safe_auc_ap(labels[mask], scores[mask])
                if n_pos < MIN_GROUP_POS or n_neg < MIN_GROUP_NEG:
                    auc, ap = np.nan, np.nan
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "setting": setting,
                        "model": model,
                        "cn_group": group,
                        "auc": auc,
                        "ap": ap,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                    }
                )
    return pd.DataFrame(rows)


def local_ranking_from_predictions(dataset: str, seed: int) -> pd.DataFrame:
    _, split, _ = load_split_bundle(dataset, seed)
    frozen = load_frozen(dataset, seed)
    pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
    rows = []
    query_rows = []
    for setting, queries in (("hard_cn", frozen["hard_cn"]), ("hard_path", frozen["hard_path"])):
        path = pred_dir / f"{setting}_context_b.csv.gz"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        mapping = {
            model: {
                int(k): float(s)
                for k, s in zip(pair_keys(frame[["source", "target"]].to_numpy(), split.n_nodes), frame[model].to_numpy())
            }
            for model in HARD_MODELS
            if model in frame.columns
        }
        for model, score_map in mapping.items():
            pos_scores = []
            neg_lists = []
            for query_id, query in enumerate(queries):
                pk = int(pair_keys(np.array([[query["positive_u"], query["positive_v"]]]), split.n_nodes)[0])
                if pk not in score_map:
                    continue
                neg_scores = []
                for neg in query["negatives"]:
                    nk = int(pair_keys(np.array([[neg["neg_u"], neg["neg_v"]]]), split.n_nodes)[0])
                    if nk not in score_map:
                        continue
                    neg_scores.append(score_map[nk])
                    query_rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "setting": setting,
                            "model": model,
                            "query_id": query_id,
                            "anchor": query.get("anchor"),
                            "matched_positive_id": pk,
                            "negative_id": nk,
                            "matching_error": query.get("expansions"),
                            "positive_score": score_map[pk],
                            "negative_score": score_map[nk],
                        }
                    )
                if not neg_scores:
                    continue
                pos_scores.append(score_map[pk])
                neg_lists.append(np.asarray(neg_scores, dtype=float))
            local = local_ranking_metrics(np.asarray(pos_scores), neg_lists)
            rows.append({"dataset": dataset, "split_seed": seed, "setting": setting, "model": model, **local})
    query_frame = pd.DataFrame(query_rows)
    out = PHASE3_ROOT / "hard_negatives" / "query_level"
    out.mkdir(parents=True, exist_ok=True)
    if not query_frame.empty:
        query_frame.to_csv(out / f"{dataset}_seed{seed}_queries.csv.gz", index=False)
    return pd.DataFrame(rows)


def refresh_extra_seed_tables():
    cn_frames = []
    local_frames = []
    original_cn = PHASE3_ROOT / "tables" / "final_cn_group_results_original_seeds.csv"
    if original_cn.exists():
        cn_frames.append(pd.read_csv(original_cn))
    original_local = PHASE3_ROOT / "hard_negatives" / "hard_negative_local_ranking_metrics_final_ocn.csv"
    if original_local.exists():
        local_frames.append(pd.read_csv(original_local))
    for dataset in ("Facebook", "LastFM"):
        for seed in EXTRA_SEEDS:
            pred = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}" / "standard_context_b.csv.gz"
            if not pred.exists():
                continue
            cn_frames.append(cn_groups_from_predictions(dataset, seed))
            local_frames.append(local_ranking_from_predictions(dataset, seed))
    if cn_frames:
        cn = pd.concat(cn_frames, ignore_index=True)
        cn.to_csv(PHASE3_ROOT / "tables" / "final_cn_group_results.csv", index=False)
    if local_frames:
        local = pd.concat(local_frames, ignore_index=True)
        local.to_csv(PHASE3_ROOT / "hard_negatives" / "hard_negative_local_ranking_metrics.csv", index=False)
    return cn_frames, local_frames


def paired_seed_statistics(metrics: pd.DataFrame, seeds) -> pd.DataFrame:
    rows = []
    sub = metrics[metrics["split_seed"].isin(list(seeds)) & metrics["setting"].isin(list(SETTINGS))]
    models = [m for m in SEED_EXTENSION_MODELS if m in set(sub["model"])]
    for dataset in sorted(sub["dataset"].unique()):
        for setting in SETTINGS:
            block = sub[(sub["dataset"] == dataset) & (sub["setting"] == setting)]
            for i, left in enumerate(models):
                for right in models[i + 1 :]:
                    merged = block[block["model"] == left][["split_seed", "auc"]].merge(
                        block[block["model"] == right][["split_seed", "auc"]],
                        on="split_seed",
                        suffixes=("_left", "_right"),
                    )
                    if merged.empty:
                        continue
                    delta = merged["auc_left"] - merged["auc_right"]
                    rows.append(
                        {
                            "dataset": dataset,
                            "setting": setting,
                            "model_left": left,
                            "model_right": right,
                            "n_seeds": int(len(merged)),
                            "delta_mean": float(delta.mean()),
                            "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else np.nan,
                            "delta_min": float(delta.min()),
                            "delta_max": float(delta.max()),
                            "n_left_higher": int((delta > 0).sum()),
                            "n_right_higher": int((delta < 0).sum()),
                            "n_ties": int((delta == 0).sum()),
                        }
                    )
    return pd.DataFrame(rows)


def write_seed_extension_tables(metrics: pd.DataFrame):
    out = PHASE3_ROOT / "seed_extension"
    out.mkdir(parents=True, exist_ok=True)
    original = metrics[metrics["split_seed"].isin(ORIGINAL_SEEDS)]
    extra = metrics[metrics["split_seed"].isin(EXTRA_SEEDS)]
    five = metrics[metrics["split_seed"].isin(ALL_SEEDS)]
    original.to_csv(out / "original_three_seed_metrics.csv", index=False)
    extra.to_csv(out / "extra_two_seed_metrics.csv", index=False)
    five.to_csv(out / "five_seed_metrics.csv", index=False)
    paired3 = paired_seed_statistics(metrics, ORIGINAL_SEEDS)
    paired3["seed_set"] = "original_3"
    paired5 = paired_seed_statistics(metrics, ALL_SEEDS)
    paired5["seed_set"] = "all_5"
    paired = pd.concat([paired3, paired5], ignore_index=True)
    paired.to_csv(out / "paired_seed_differences.csv", index=False)
    summary_rows = []
    for seed_set, seeds in (("original_3", ORIGINAL_SEEDS), ("all_5", ALL_SEEDS)):
        block = metrics[metrics["split_seed"].isin(seeds) & metrics["setting"].isin(list(SETTINGS))]
        for (dataset, model, setting), group in block.groupby(["dataset", "model", "setting"]):
            auc_mean, auc_std = mean_std(group["auc"])
            ap_mean, ap_std = mean_std(group["ap"])
            summary_rows.append(
                {
                    "seed_set": seed_set,
                    "dataset": dataset,
                    "model": model,
                    "setting": setting,
                    "n_seeds": int(group["split_seed"].nunique()),
                    "auc_mean": auc_mean,
                    "auc_std": auc_std,
                    "ap_mean": ap_mean,
                    "ap_std": ap_std,
                }
            )
    pd.DataFrame(summary_rows).to_csv(out / "seed_extension_summary.csv", index=False)
    return paired
