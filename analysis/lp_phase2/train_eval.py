"""Train LastFM models and rescore Facebook under the phase-2 OCN protocol."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lp_analysis.community import community_group, detect_communities
from lp_analysis.data import adjacency_from_edges, split_edges, stack_labeled
from lp_analysis.features import StructuralFeatures
from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_v2.config import NODE2VEC_TRIALS, OCN_TRIALS, REFINED_TRIALS
from lp_v2.legacy import fit_legacy, load_legacy_checkpoint, save_legacy_checkpoint, score_legacy
from lp_v2.node2vec import Node2VecModel, fit_node2vec
from lp_v2.ocn import OCNModel, count_parameters as ocn_params, fit_ocn
from lp_v2.refined_gae import RefinedGAEModel, count_parameters as refined_params, fit_refined_gae

from .config import (
    MAIN_MODELS,
    PHASE1_V2_ROOT,
    PHASE2_ROOT,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
)
from .data import load_dataset, split_quality
from .protocol import (
    build_eval_candidates,
    score_ocn_official_batch,
    score_ocn_setting_full,
    score_ocn_union_context,
)


HEURISTICS = ["PA", "CN", "RA", "L3", "L3-norm", "Katz"]
LEGACY = ["SVD-LR", "GAE-dot", "GAE-LR", "GAE+Struct", "Struct-LR"]


def _select_trial(trials, fit_fn, split, label: str):
    records = []
    best = None
    best_auc = -1.0
    for i, trial in enumerate(trials):
        t0 = time.perf_counter()
        model = fit_fn(split, trial)
        elapsed = time.perf_counter() - t0
        records.append({"trial": i, "val_auc": model.val_auc, "seconds": elapsed, **trial, "checkpoint_id": model.checkpoint_id})
        print(f"  [{label}] trial {i} val_auc={model.val_auc:.4f} time={elapsed:.1f}s {trial}", flush=True)
        if model.val_auc > best_auc:
            best_auc = model.val_auc
            best = model
    return best, records


def _save_split(split, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path / "split.npz",
        structure_edges=split.structure_edges,
        train_pos=split.train_pos,
        train_neg=split.train_neg,
        val_pos=split.val_pos,
        val_neg=split.val_neg,
        test_pos=split.test_pos,
        test_neg=split.test_neg,
        degrees=split.degrees,
    )


def train_dataset_seed(dataset_name: str, seed: int, device: str = "cpu", resume: bool = True) -> dict:
    dataset = load_dataset(dataset_name)
    split = split_edges(dataset["n_nodes"], dataset["edges"], seed)
    seed_dir = PHASE2_ROOT / "checkpoints" / dataset["name"] / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    _save_split(split, seed_dir)
    features = StructuralFeatures(split.adjacency)
    artifacts = {"split": split, "features": features, "dataset": dataset}

    t0 = time.perf_counter()
    legacy_path = seed_dir / "legacy.pkl"
    if resume and legacy_path.exists():
        artifacts["legacy"] = load_legacy_checkpoint(legacy_path)
        artifacts["legacy_seconds"] = 0.0
    else:
        artifacts["legacy"] = fit_legacy(split, features, device=device)
        save_legacy_checkpoint(artifacts["legacy"], legacy_path)
        artifacts["legacy_seconds"] = time.perf_counter() - t0
    print(f"  legacy ready in {artifacts['legacy_seconds']:.1f}s", flush=True)

    n2v_path = seed_dir / "node2vec.pkl"
    if resume and n2v_path.exists():
        artifacts["node2vec"] = Node2VecModel.load_checkpoint(n2v_path)
        artifacts["node2vec_seconds"] = 0.0
    else:
        t0 = time.perf_counter()
        best, records = _select_trial(NODE2VEC_TRIALS, lambda s, cfg: fit_node2vec(s, cfg), split, "node2vec")
        best.save_checkpoint(n2v_path)
        pd.DataFrame(records).to_csv(seed_dir / "node2vec_trials.csv", index=False)
        artifacts["node2vec"] = best
        artifacts["node2vec_seconds"] = time.perf_counter() - t0

    refined_path = seed_dir / "refined_gae.pt"
    if resume and refined_path.exists():
        artifacts["refined"] = RefinedGAEModel.load_checkpoint(refined_path, split.adjacency, device=device)
        artifacts["refined_seconds"] = 0.0
    else:
        t0 = time.perf_counter()
        best, records = _select_trial(
            REFINED_TRIALS, lambda s, cfg: fit_refined_gae(s, cfg, device=device), split, "Refined-GAE-adapted"
        )
        best.save_checkpoint(refined_path)
        pd.DataFrame(records).to_csv(seed_dir / "refined_trials.csv", index=False)
        artifacts["refined"] = best
        artifacts["refined_seconds"] = time.perf_counter() - t0

    ocn_path = seed_dir / "ocn.pt"
    if resume and ocn_path.exists():
        artifacts["ocn"] = OCNModel.load_checkpoint(ocn_path, split.adjacency, device=device)
        artifacts["ocn_seconds"] = 0.0
    else:
        t0 = time.perf_counter()
        trials = [{**cfg, "variant": "full"} for cfg in OCN_TRIALS]
        best, records = _select_trial(trials, lambda s, cfg: fit_ocn(s, cfg, device=device), split, "OCN")
        best.save_checkpoint(ocn_path)
        pd.DataFrame(records).to_csv(seed_dir / "ocn_trials.csv", index=False)
        artifacts["ocn"] = best
        artifacts["ocn_seconds"] = time.perf_counter() - t0

    labels, comm_stats = detect_communities(split.n_nodes, split.structure_edges, seed)
    np.save(seed_dir / "louvain_labels.npy", labels)
    (seed_dir / "community_stats.json").write_text(json.dumps(comm_stats, indent=2))
    artifacts["communities"] = labels
    artifacts["community_stats"] = comm_stats
    meta = {
        "dataset": dataset["name"],
        "seed": seed,
        "n_nodes": split.n_nodes,
        "legacy_seconds": artifacts["legacy_seconds"],
        "node2vec_seconds": artifacts["node2vec_seconds"],
        "refined_seconds": artifacts["refined_seconds"],
        "ocn_seconds": artifacts["ocn_seconds"],
        "node2vec_config": artifacts["node2vec"].config,
        "refined_config": artifacts["refined"].config,
        "ocn_config": artifacts["ocn"].config,
        "refined_params": refined_params(split.n_nodes, artifacts["refined"].config),
        "ocn_params": ocn_params(split.n_nodes, artifacts["ocn"].config),
        "node2vec_params": int(split.n_nodes * artifacts["node2vec"].config["dim"]),
        "split_quality": split_quality(dataset, seed),
    }
    (seed_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    artifacts["meta"] = meta
    return artifacts


def score_artifacts(artifacts, ocn_protocol: str = "union"):
    split = artifacts["split"]
    features = artifacts["features"]
    cand = build_eval_candidates(split)
    t0 = time.perf_counter()
    std_scores = _score_non_ocn(artifacts, cand["standard_pairs"])
    dc_scores = _score_non_ocn(artifacts, cand["dc_pairs"])
    if ocn_protocol == "union":
        std_ocn, dc_ocn, union_pairs, union_scores = score_ocn_union_context(
            artifacts["ocn"], cand["standard_pairs"], cand["dc_pairs"], split.n_nodes
        )
        cand["union_pairs"] = union_pairs
        cand["union_scores"] = union_scores
    elif ocn_protocol == "setting_full":
        std_ocn = score_ocn_setting_full(artifacts["ocn"], cand["standard_pairs"])
        dc_ocn = score_ocn_setting_full(artifacts["ocn"], cand["dc_pairs"])
    elif ocn_protocol == "official_batch":
        std_ocn = score_ocn_official_batch(artifacts["ocn"], cand["standard_pairs"])
        dc_ocn = score_ocn_official_batch(artifacts["ocn"], cand["dc_pairs"])
    else:
        raise ValueError(ocn_protocol)
    std_scores["OCN"] = std_ocn
    dc_scores["OCN"] = dc_ocn
    infer_seconds = time.perf_counter() - t0
    return cand, std_scores, dc_scores, infer_seconds


def _score_non_ocn(artifacts, edges):
    features = artifacts["features"]
    feat = features.transform(edges)
    scores = {name: feat[name].to_numpy(dtype=float) for name in HEURISTICS}
    scores.update(score_legacy(artifacts["legacy"], features, edges))
    scores["node2vec"] = artifacts["node2vec"].predict(edges)
    scores["Refined-GAE-adapted"] = artifacts["refined"].predict(edges)
    return scores


def wide_table(dataset, seed, setting, pairs, labels, scores, degrees, cn, communities):
    frame = pd.DataFrame(
        {
            "dataset": dataset,
            "split_seed": seed,
            "setting": setting,
            "source": pairs[:, 0],
            "target": pairs[:, 1],
            "label": labels,
            "degree_source": degrees[pairs[:, 0]],
            "degree_target": degrees[pairs[:, 1]],
            "CN_count": cn,
            "cn_group": assign_cn_groups(cn),
            "community_group": community_group(communities, pairs),
        }
    )
    for model in MAIN_MODELS:
        frame[model] = scores[model]
    return frame


def evaluate_seed(dataset_name: str, seed: int, artifacts: dict, ocn_protocol: str = "union"):
    split = artifacts["split"]
    features = artifacts["features"]
    cand, std_scores, dc_scores, infer_seconds = score_artifacts(artifacts, ocn_protocol=ocn_protocol)
    std_cn = features.common_neighbors(cand["standard_pairs"])
    dc_cn = features.common_neighbors(cand["dc_pairs"])
    std_wide = wide_table(
        dataset_name, seed, SETTING_STANDARD, cand["standard_pairs"], cand["standard_labels"],
        std_scores, split.degrees, std_cn, artifacts["communities"],
    )
    dc_wide = wide_table(
        dataset_name, seed, SETTING_DEGREE_CORRECTED, cand["dc_pairs"], cand["dc_labels"],
        dc_scores, split.degrees, dc_cn, artifacts["communities"],
    )
    pred_dir = PHASE2_ROOT / "predictions" / dataset_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    std_wide.to_csv(pred_dir / f"standard_wide_seed_{seed}.csv.gz", index=False, compression="gzip")
    dc_wide.to_csv(pred_dir / f"degree_corrected_wide_seed_{seed}.csv.gz", index=False, compression="gzip")
    if "union_pairs" in cand:
        pd.DataFrame(
            {"source": cand["union_pairs"][:, 0], "target": cand["union_pairs"][:, 1], "OCN": cand["union_scores"]}
        ).to_csv(pred_dir / f"ocn_union_seed_{seed}.csv.gz", index=False, compression="gzip")
    rows = []
    for setting, wide in ((SETTING_STANDARD, std_wide), (SETTING_DEGREE_CORRECTED, dc_wide)):
        for model in MAIN_MODELS:
            auc, ap, n_pos, n_neg = safe_auc_ap(wide.label, wide[model])
            rows.append(
                {
                    "dataset": dataset_name,
                    "split_seed": seed,
                    "setting": setting,
                    "model": model,
                    "variant": "main",
                    "ocn_protocol": ocn_protocol if model == "OCN" else "batch_invariant",
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "infer_seconds": infer_seconds,
                }
            )
    return std_wide, dc_wide, pd.DataFrame(rows), cand


def load_facebook_phase1_artifacts(seed: int):
    dataset = load_dataset("Facebook")
    split = split_edges(dataset["n_nodes"], dataset["edges"], seed)
    seed_dir = PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}"
    artifacts = {
        "split": split,
        "features": StructuralFeatures(split.adjacency),
        "dataset": dataset,
        "legacy": load_legacy_checkpoint(seed_dir / "legacy.pkl"),
        "node2vec": Node2VecModel.load_checkpoint(seed_dir / "node2vec.pkl"),
        "refined": RefinedGAEModel.load_checkpoint(seed_dir / "refined_gae.pt", split.adjacency),
        "ocn": OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency),
        "communities": np.load(seed_dir / "louvain_labels.npy"),
    }
    return artifacts


def rescore_facebook_seed(seed: int):
    artifacts = load_facebook_phase1_artifacts(seed)
    outputs = {}
    for protocol in ("union", "setting_full", "official_batch"):
        cand, std_scores, dc_scores, infer_seconds = score_artifacts(artifacts, ocn_protocol=protocol)
        outputs[protocol] = {
            "std_ocn": std_scores["OCN"],
            "dc_ocn": dc_scores["OCN"],
            "infer_seconds": infer_seconds,
            "cand": cand,
        }
    # Main Facebook tables: reuse phase1_v2 non-OCN scores, replace OCN with union context.
    pred_dir = PHASE2_ROOT / "predictions" / "Facebook"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    for setting, key, ocn_key in (
        (SETTING_STANDARD, "standard", "std_ocn"),
        (SETTING_DEGREE_CORRECTED, "degree_corrected", "dc_ocn"),
    ):
        wide = pd.read_csv(PHASE1_V2_ROOT / "predictions" / f"{key}_wide_seed_{seed}.csv.gz")
        wide["dataset"] = "Facebook"
        for protocol, payload in outputs.items():
            wide[f"OCN_{protocol}"] = payload[ocn_key]
            auc, ap, n_pos, n_neg = safe_auc_ap(wide.label, payload[ocn_key])
            metric_rows.append(
                {
                    "dataset": "Facebook",
                    "split_seed": seed,
                    "setting": setting,
                    "model": "OCN",
                    "variant": protocol,
                    "ocn_protocol": protocol,
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "infer_seconds": payload["infer_seconds"],
                }
            )
        wide["OCN"] = outputs["union"][ocn_key]
        wide.to_csv(pred_dir / f"{key}_wide_seed_{seed}.csv.gz", index=False, compression="gzip")
        for model in MAIN_MODELS:
            if model == "OCN":
                continue
            auc, ap, n_pos, n_neg = safe_auc_ap(wide.label, wide[model])
            metric_rows.append(
                {
                    "dataset": "Facebook",
                    "split_seed": seed,
                    "setting": setting,
                    "model": model,
                    "variant": "main",
                    "ocn_protocol": "batch_invariant",
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "infer_seconds": np.nan,
                }
            )
    return pd.DataFrame(metric_rows)
