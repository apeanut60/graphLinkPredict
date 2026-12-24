"""Score frozen checkpoints on Standard / DC / DM / Hard candidates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lp_analysis.community import community_group
from lp_analysis.data import pair_keys, stack_labeled
from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_v2.legacy import score_legacy

from .candidates import load_frozen
from .config import (
    HARD_MODELS,
    MAIN_MODELS,
    MIN_GROUP_NEG,
    MIN_GROUP_POS,
    ORIGINAL_SEEDS,
    PHASE3_ROOT,
    SETTING_DC,
    SETTING_DM,
    SETTING_HARD_CN,
    SETTING_HARD_PATH,
    SETTING_STANDARD,
)
from .load import load_historical_models, load_split_bundle
from .metrics_local import local_ranking_metrics
from .ocn_context import score_in_context


HEURISTICS = ["PA", "CN", "RA", "L3", "L3-norm", "Katz"]


def score_non_ocn(models: dict, features, edges: np.ndarray) -> dict[str, np.ndarray]:
    feat = features.transform(edges)
    scores = {name: feat[name].to_numpy(dtype=float) for name in HEURISTICS}
    scores.update(score_legacy(models["legacy"], features, edges))
    scores["node2vec"] = models["node2vec"].predict(edges)
    scores["Refined-GAE-adapted"] = models["refined"].predict(edges)
    return scores


def setting_candidates(split, frozen) -> dict:
    payload = frozen["payload"]
    std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
    dc_pairs, dc_labels = stack_labeled(split.test_pos, payload["dc_neg"])
    dm_pairs, dm_labels = stack_labeled(payload["dm_pos"], payload["dm_neg"])
    hard_cn_pairs, hard_cn_labels = stack_labeled(split.test_pos, payload["hard_cn_neg_unique"])
    hard_path_pairs, hard_path_labels = stack_labeled(split.test_pos, payload["hard_path_neg_unique"])
    dm_keys = set(map(int, pair_keys(payload["dm_pos"], split.n_nodes)))
    std_mask = np.array([int(k) in dm_keys for k in pair_keys(split.test_pos, split.n_nodes)])
    return {
        SETTING_STANDARD: (std_pairs, std_labels),
        SETTING_DC: (dc_pairs, dc_labels),
        SETTING_DM: (dm_pairs, dm_labels),
        SETTING_HARD_CN: (hard_cn_pairs, hard_cn_labels),
        SETTING_HARD_PATH: (hard_path_pairs, hard_path_labels),
        "dm_positive_mask": std_mask,
        "dm_pos": payload["dm_pos"],
        "test_union": payload["test_union"],
        "context_a": payload["context_a"],
        "val_union": payload["val_union"],
    }


def score_models_on_pairs(models, features, pairs, ocn_model, ocn_context) -> dict[str, np.ndarray]:
    scores = score_non_ocn(models, features, pairs)
    scores["OCN"] = score_in_context(ocn_model, ocn_context, pairs)
    return scores


def _cn_group_rows(dataset, seed, setting, model, labels, scores, cn, min_pos=MIN_GROUP_POS, min_neg=MIN_GROUP_NEG):
    rows = []
    groups = assign_cn_groups(cn)
    for group in ("CN=0", "CN=1-2", "CN>=3"):
        mask = groups == group
        auc, ap, n_pos, n_neg = safe_auc_ap(labels[mask], scores[mask])
        if n_pos < min_pos or n_neg < min_neg:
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
    return rows


def evaluate_historical_seed(dataset: str, seed: int, ocn_model=None, context_name: str = "context_b") -> dict:
    _, split, features = load_split_bundle(dataset, seed)
    models = load_historical_models(dataset, seed, split)
    frozen = load_frozen(dataset, seed)
    cand = setting_candidates(split, frozen)
    ocn = ocn_model if ocn_model is not None else models["ocn_historical"]
    context = cand["test_union"] if context_name == "context_b" else cand["context_a"]
    metric_rows = []
    cn_rows = []
    pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    communities = models["communities"]
    for setting in (SETTING_STANDARD, SETTING_DC, SETTING_DM, SETTING_HARD_CN, SETTING_HARD_PATH):
        pairs, labels = cand[setting]
        scores = score_models_on_pairs(models, features, pairs, ocn, context)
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
                "community_group": community_group(communities, pairs) if communities is not None else "NA",
                "checkpoint_id": ocn.checkpoint_id,
                "context_id": context_name,
                "candidate_set_id": f"{dataset}_seed{seed}_{setting}",
                "training_sampling": "standard",
                "variant": "main",
            }
        )
        for model in MAIN_MODELS:
            frame[model] = scores[model]
            auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores[model])
            metric_rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "setting": setting,
                    "model": model,
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "context_id": context_name,
                    "checkpoint_id": ocn.checkpoint_id if model == "OCN" else model,
                }
            )
            cn_rows.extend(_cn_group_rows(dataset, seed, setting, model, labels, scores[model], cn))
        frame.to_csv(pred_dir / f"{setting}_{context_name}.csv.gz", index=False)
    # Paired Standard/DC on the DM-covered positive subset.
    dm_pos = cand["dm_pos"]
    if len(dm_pos):
        dm_keys = set(map(int, pair_keys(dm_pos, split.n_nodes)))
        for setting, neg in ((SETTING_STANDARD, split.test_neg), (SETTING_DC, frozen["payload"]["dc_neg"])):
            pos_mask = np.array([int(k) in dm_keys for k in pair_keys(split.test_pos, split.n_nodes)])
            pairs, labels = stack_labeled(split.test_pos[pos_mask], neg)
            scores = score_models_on_pairs(models, features, pairs, ocn, context)
            for model in MAIN_MODELS:
                auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores[model])
                metric_rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "setting": f"{setting}_on_dm_subset",
                        "model": model,
                        "auc": auc,
                        "ap": ap,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "context_id": context_name,
                        "checkpoint_id": ocn.checkpoint_id if model == "OCN" else model,
                    }
                )
    local_rows = []
    for setting, queries in ((SETTING_HARD_CN, frozen["hard_cn"]), (SETTING_HARD_PATH, frozen["hard_path"])):
        query_pairs = []
        for query in queries:
            query_pairs.append((query["positive_u"], query["positive_v"]))
            for neg in query["negatives"]:
                query_pairs.append((neg["neg_u"], neg["neg_v"]))
        query_pairs = np.asarray(query_pairs, dtype=np.int64) if query_pairs else np.zeros((0, 2), dtype=np.int64)
        if len(query_pairs) == 0:
            continue
        unique = np.unique(np.sort(query_pairs, axis=1), axis=0)
        scores = score_models_on_pairs(models, features, unique, ocn, context)
        mapping = {
            model: {int(k): float(s) for k, s in zip(pair_keys(unique, split.n_nodes), scores[model])}
            for model in HARD_MODELS
        }
        for model in HARD_MODELS:
            pos_scores = []
            neg_lists = []
            for query in queries:
                pk = int(pair_keys(np.array([[query["positive_u"], query["positive_v"]]]), split.n_nodes)[0])
                pos_scores.append(mapping[model][pk])
                neg_lists.append(
                    np.array(
                        [
                            mapping[model][int(pair_keys(np.array([[neg["neg_u"], neg["neg_v"]]]), split.n_nodes)[0])]
                            for neg in query["negatives"]
                        ],
                        dtype=float,
                    )
                )
            local = local_ranking_metrics(np.asarray(pos_scores), neg_lists)
            local_rows.append({"dataset": dataset, "split_seed": seed, "setting": setting, "model": model, **local})
    return {
        "metrics": pd.DataFrame(metric_rows),
        "cn": pd.DataFrame(cn_rows),
        "local": pd.DataFrame(local_rows),
        "split": split,
        "features": features,
        "models": models,
        "frozen": frozen,
        "cand": cand,
        "ocn": ocn,
        "context": context,
    }
