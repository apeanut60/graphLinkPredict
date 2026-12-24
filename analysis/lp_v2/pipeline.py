"""Unified phase-1 v2 training, paired scoring, Exp 1/2, and diagnostics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lp_analysis.community import community_group, detect_communities
from lp_analysis.data import load_facebook_edges, pair_keys, split_edges, stack_labeled
from lp_analysis.features import StructuralFeatures
from lp_analysis.interface import historical_standard_wide, save_split_artifacts, write_metadata
from lp_analysis.metrics import assign_cn_groups, mean_std, overlap_at_k, safe_auc_ap, topk_indices
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives

from .config import (
    CN_GROUPS,
    COMMUNITY_GROUPS,
    DATASET_NAME,
    DEFAULT_SEEDS,
    EVAL_SEED_OFFSET,
    FAMILY,
    HEURISTIC_MODELS,
    HISTORICAL_RESULTS,
    LEGACY_LEARNED,
    MODELS,
    NODE2VEC_TRIALS,
    OCN_TRIALS,
    PHASE1_V2_ROOT,
    REFINED_TRIALS,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
    TOPK_VALUES,
)
from .legacy import fit_legacy, load_legacy_checkpoint, save_legacy_checkpoint, score_legacy
from .node2vec import Node2VecModel, fit_node2vec
from .ocn import OCNModel, count_parameters as ocn_params, fit_ocn
from .plots import (
    plot_cn_community_heatmap,
    plot_cn_group_performance,
    plot_degree_bias_delta,
    plot_degree_bias_performance,
    plot_topk_overlap_heatmap,
    plot_topk_performance,
)
from .refined_gae import RefinedGAEModel, count_parameters as refined_params, fit_refined_gae


def _dirs(root: Path) -> dict[str, Path]:
    paths = {
        "root": root,
        "audit": root / "audit",
        "model_integration": root / "model_integration",
        "checkpoints": root / "checkpoints",
        "predictions": root / "predictions",
        "exp1": root / "exp1_degree_bias",
        "exp2": root / "exp2_structural",
        "tables": root / "tables",
        "figures": root / "figures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _wide(seed, setting, pairs, labels, scores, degrees, cn) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "dataset": DATASET_NAME,
            "split_seed": seed,
            "setting": setting,
            "source": pairs[:, 0],
            "target": pairs[:, 1],
            "label": labels,
            "degree_source": degrees[pairs[:, 0]],
            "degree_target": degrees[pairs[:, 1]],
            "CN_count": cn,
        }
    )
    for model in MODELS:
        frame[model] = np.asarray(scores[model], dtype=float)
    return frame


def _long(wide: pd.DataFrame, checkpoint_ids: dict[str, str]) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        part = wide[["dataset", "split_seed", "setting", "source", "target", "label", model]].copy()
        part = part.rename(columns={model: "score"})
        part["model"] = model
        part["checkpoint_id"] = checkpoint_ids[model]
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    return long[["dataset", "split_seed", "model", "setting", "source", "target", "label", "score", "checkpoint_id"]]


def _assert_finite(wide: pd.DataFrame) -> None:
    if wide[["source", "target"]].duplicated().any():
        raise AssertionError("Duplicate candidates")
    if not (wide.source < wide.target).all():
        raise AssertionError("Non-canonical candidates")
    for model in MODELS:
        values = wide[model].to_numpy(dtype=float)
        if values.shape != (len(wide),):
            raise AssertionError(f"Bad score shape for {model}")
        if not np.isfinite(values).all():
            raise AssertionError(f"Non-finite scores for {model}")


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


def train_seed(split, features, seed_dir: Path, device: str, resume: bool) -> dict:
    seed_dir.mkdir(parents=True, exist_ok=True)
    meta_path = seed_dir / "train_meta.json"
    artifacts = {}

    legacy_path = seed_dir / "legacy.pkl"
    if resume and legacy_path.exists():
        artifacts["legacy"] = load_legacy_checkpoint(legacy_path)
        print(f"  loaded legacy checkpoint {legacy_path}", flush=True)
    else:
        t0 = time.perf_counter()
        legacy = fit_legacy(split, features, device=device)
        save_legacy_checkpoint(legacy, legacy_path)
        artifacts["legacy"] = legacy
        artifacts["legacy_seconds"] = time.perf_counter() - t0
        print(f"  legacy trained in {artifacts['legacy_seconds']:.1f}s epoch={legacy.gae_epoch}", flush=True)

    n2v_path = seed_dir / "node2vec.pkl"
    n2v_trials_path = seed_dir / "node2vec_trials.csv"
    if resume and n2v_path.exists():
        artifacts["node2vec"] = Node2VecModel.load_checkpoint(n2v_path)
        print(f"  loaded node2vec checkpoint {n2v_path}", flush=True)
    else:
        best, records = _select_trial(NODE2VEC_TRIALS, lambda s, cfg: fit_node2vec(s, cfg), split, "node2vec")
        best.save_checkpoint(n2v_path)
        pd.DataFrame(records).to_csv(n2v_trials_path, index=False)
        artifacts["node2vec"] = best
        artifacts["node2vec_trials"] = records

    refined_path = seed_dir / "refined_gae.pt"
    refined_trials_path = seed_dir / "refined_trials.csv"
    if resume and refined_path.exists():
        artifacts["refined"] = RefinedGAEModel.load_checkpoint(refined_path, split.adjacency, device=device)
        print(f"  loaded Refined-GAE checkpoint {refined_path}", flush=True)
    else:
        best, records = _select_trial(
            REFINED_TRIALS, lambda s, cfg: fit_refined_gae(s, cfg, device=device), split, "Refined-GAE-adapted"
        )
        best.save_checkpoint(refined_path)
        pd.DataFrame(records).to_csv(refined_trials_path, index=False)
        artifacts["refined"] = best
        artifacts["refined_trials"] = records

    ocn_path = seed_dir / "ocn.pt"
    ocn_trials_path = seed_dir / "ocn_trials.csv"
    if resume and ocn_path.exists():
        artifacts["ocn"] = OCNModel.load_checkpoint(ocn_path, split.adjacency, device=device)
        print(f"  loaded OCN checkpoint {ocn_path}", flush=True)
    else:
        best, records = _select_trial(OCN_TRIALS, lambda s, cfg: fit_ocn(s, cfg, device=device), split, "OCN")
        best.save_checkpoint(ocn_path)
        pd.DataFrame(records).to_csv(ocn_trials_path, index=False)
        artifacts["ocn"] = best
        artifacts["ocn_trials"] = records

    write_metadata(
        meta_path,
        {
            "split_seed": split.seed,
            "legacy_checkpoint_id": artifacts["legacy"].checkpoint_id.replace("refit_", "v2_"),
            "node2vec_checkpoint_id": artifacts["node2vec"].checkpoint_id,
            "refined_checkpoint_id": artifacts["refined"].checkpoint_id,
            "ocn_checkpoint_id": artifacts["ocn"].checkpoint_id,
            "node2vec_val_auc": artifacts["node2vec"].val_auc,
            "refined_val_auc": artifacts["refined"].val_auc,
            "ocn_val_auc": artifacts["ocn"].val_auc,
            "legacy_gae_epoch": artifacts["legacy"].gae_epoch,
            "legacy_gae_val_auc": artifacts["legacy"].gae_val_auc,
            "refined_params": refined_params(split.n_nodes, artifacts["refined"].config),
            "ocn_params": ocn_params(split.n_nodes, artifacts["ocn"].config),
            "node2vec_config": artifacts["node2vec"].config,
            "refined_config": artifacts["refined"].config,
            "ocn_config": artifacts["ocn"].config,
        },
    )
    return artifacts


def score_all(split, features, artifacts) -> tuple[dict, dict]:
    def _scores(edges):
        feat = features.transform(edges)
        scores = {name: feat[name].to_numpy(dtype=float) for name in HEURISTIC_MODELS}
        scores.update(score_legacy(artifacts["legacy"], features, edges))
        scores["node2vec"] = artifacts["node2vec"].predict(edges)
        scores["Refined-GAE-adapted"] = artifacts["refined"].predict(edges)
        scores["OCN"] = artifacts["ocn"].predict(edges)
        return scores

    checkpoint_ids = {model: "heuristic_structure_graph" for model in HEURISTIC_MODELS}
    legacy_id = artifacts["legacy"].checkpoint_id.replace("refit_", "v2_")
    for model in LEGACY_LEARNED:
        checkpoint_ids[model] = legacy_id
    checkpoint_ids["node2vec"] = artifacts["node2vec"].checkpoint_id
    checkpoint_ids["Refined-GAE-adapted"] = artifacts["refined"].checkpoint_id
    checkpoint_ids["OCN"] = artifacts["ocn"].checkpoint_id
    return _scores, checkpoint_ids


def _group_eval(wide, group_values, groups, seed, setting):
    metric_rows, count_rows = [], []
    for group in groups:
        mask = group_values == group
        subset = wide.loc[mask]
        n_pos = int((subset.label == 1).sum())
        n_neg = int((subset.label == 0).sum())
        count_rows.append(
            {"split_seed": seed, "setting": setting, "group": group, "n_pos": n_pos, "n_neg": n_neg, "n_total": int(mask.sum())}
        )
        for model in MODELS:
            auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if len(subset) else (np.nan, np.nan, 0, 0)
            metric_rows.append(
                {
                    "split_seed": seed,
                    "setting": setting,
                    "group": group,
                    "model": model,
                    "family": FAMILY[model],
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "metric_defined": bool(np.isfinite(auc)),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(count_rows)


def _summarize(metrics: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, part in metrics.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        auc_mean, auc_std = mean_std(part["auc"])
        ap_mean, ap_std = mean_std(part["ap"])
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "auc_mean": auc_mean,
                "auc_std": auc_std,
                "ap_mean": ap_mean,
                "ap_std": ap_std,
                "n_pos_mean": float(part["n_pos"].mean()) if "n_pos" in part else np.nan,
                "n_neg_mean": float(part["n_neg"].mean()) if "n_neg" in part else np.nan,
                "valid_runs": int(np.isfinite(part["auc"]).sum()),
                "n_runs": int(len(part)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_phase1_v2(seeds=None, device: str = "cpu", resume: bool = True) -> dict:
    seeds = list(seeds or DEFAULT_SEEDS)
    torch.set_num_threads(4)
    paths = _dirs(PHASE1_V2_ROOT)
    n_nodes, edges, _, data_sha = load_facebook_edges()

    metrics_rows = []
    pairing_rows = []
    cn_metric_frames = []
    cn_count_frames = []
    comm_metric_frames = []
    comm_count_frames = []
    cross_rows = []
    cross_auc_rows = []
    topk_metric_rows = []
    topk_overlap_rows = []
    unique_rows = []
    endpoint_frames = []
    integrity_rows = []
    sampling_rows = []
    repro_rows = []
    model_rows = []
    wide_store = {}

    for seed in seeds:
        print(f"[phase1_v2] seed={seed}", flush=True)
        split = split_edges(n_nodes, edges, seed)
        if len(split.structure_edges) != 52940 or len(split.test_pos) != 8824:
            raise AssertionError(f"Unexpected split sizes for seed {seed}")
        seed_dir = paths["checkpoints"] / f"seed_{seed}"
        save_split_artifacts(split, seed_dir)
        features = StructuralFeatures(split.adjacency)
        artifacts = train_seed(split, features, seed_dir, device=device, resume=resume)
        score_fn, checkpoint_ids = score_all(split, features, artifacts)

        historical = historical_standard_wide(seed)
        std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
        if not (
            np.array_equal(historical.source.to_numpy(), std_pairs[:, 0])
            and np.array_equal(historical.target.to_numpy(), std_pairs[:, 1])
            and np.array_equal(historical.label.to_numpy(), std_labels)
        ):
            raise AssertionError(f"Standard candidates drifted from historical order for seed {seed}")

        eval_seed = EVAL_SEED_OFFSET + seed
        forbidden = known_edge_keys(split.full_edges, split.n_nodes)
        dc_neg, sample_meta = sample_degree_corrected_negatives(
            split.degrees, n_needed=len(split.test_pos), forbidden_keys=forbidden, rng=np.random.default_rng(eval_seed)
        )
        sample_meta.update({"split_seed": seed, "eval_seed": eval_seed})
        sampling_rows.append(sample_meta)
        dc_pairs, dc_labels = stack_labeled(split.test_pos, dc_neg)

        t0 = time.perf_counter()
        std_scores = score_fn(std_pairs)
        dc_scores = score_fn(dc_pairs)
        infer_seconds = time.perf_counter() - t0

        std_cn = features.common_neighbors(std_pairs)
        dc_cn = features.common_neighbors(dc_pairs)
        std_wide = _wide(seed, SETTING_STANDARD, std_pairs, std_labels, std_scores, split.degrees, std_cn)
        dc_wide = _wide(seed, SETTING_DEGREE_CORRECTED, dc_pairs, dc_labels, dc_scores, split.degrees, dc_cn)
        _assert_finite(std_wide)
        _assert_finite(dc_wide)
        wide_store[(seed, SETTING_STANDARD)] = std_wide
        wide_store[(seed, SETTING_DEGREE_CORRECTED)] = dc_wide

        std_long = _long(std_wide, checkpoint_ids)
        dc_long = _long(dc_wide, checkpoint_ids)
        std_long.to_csv(paths["predictions"] / f"standard_seed_{seed}.csv.gz", index=False, compression="gzip")
        dc_long.to_csv(paths["predictions"] / f"degree_corrected_seed_{seed}.csv.gz", index=False, compression="gzip")
        std_wide.to_csv(paths["predictions"] / f"standard_wide_seed_{seed}.csv.gz", index=False, compression="gzip")
        dc_wide.to_csv(paths["predictions"] / f"degree_corrected_wide_seed_{seed}.csv.gz", index=False, compression="gzip")

        # Reload checks: same checkpoint must reproduce both settings.
        reloaded_legacy = load_legacy_checkpoint(seed_dir / "legacy.pkl")
        reloaded_n2v = Node2VecModel.load_checkpoint(seed_dir / "node2vec.pkl")
        reloaded_refined = RefinedGAEModel.load_checkpoint(seed_dir / "refined_gae.pt", split.adjacency, device=device)
        reloaded_ocn = OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency, device=device)
        reload_scores = {
            "node2vec": reloaded_n2v.predict(std_pairs),
            "Refined-GAE-adapted": reloaded_refined.predict(std_pairs),
            "OCN": reloaded_ocn.predict(std_pairs),
        }
        reload_scores.update(score_legacy(reloaded_legacy, features, std_pairs))
        for model, values in reload_scores.items():
            max_diff = float(np.max(np.abs(values - std_scores[model])))
            pairing_rows.append(
                {
                    "split_seed": seed,
                    "model": model,
                    "standard_checkpoint_id": checkpoint_ids[model],
                    "degree_corrected_checkpoint_id": checkpoint_ids[model],
                    "same_checkpoint": True,
                    "reload_max_abs_diff": max_diff,
                    "reload_match": bool(max_diff < 1e-6),
                }
            )

        for setting, wide in ((SETTING_STANDARD, std_wide), (SETTING_DEGREE_CORRECTED, dc_wide)):
            for model in MODELS:
                auc, ap, n_pos, n_neg = safe_auc_ap(wide.label, wide[model])
                metrics_rows.append(
                    {
                        "split_seed": seed,
                        "setting": setting,
                        "model": model,
                        "auc": auc,
                        "ap": ap,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "checkpoint_id": checkpoint_ids[model],
                    }
                )
            endpoint_frames.append(
                pd.concat(
                    [
                        wide[["split_seed", "setting", "label", "degree_source"]].rename(columns={"degree_source": "degree"}),
                        wide[["split_seed", "setting", "label", "degree_target"]].rename(columns={"degree_target": "degree"}),
                    ],
                    ignore_index=True,
                )
            )
            full = set(map(int, pair_keys(split.full_edges, split.n_nodes)))
            structure = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
            pos_keys = set(map(int, pair_keys(wide.loc[wide.label == 1, ["source", "target"]].to_numpy(), split.n_nodes)))
            neg_keys = set(map(int, pair_keys(wide.loc[wide.label == 0, ["source", "target"]].to_numpy(), split.n_nodes)))
            integrity_rows.append(
                {
                    "split_seed": seed,
                    "setting": setting,
                    "n_structure_edges": int(len(split.structure_edges)),
                    "n_pos": int((wide.label == 1).sum()),
                    "n_neg": int((wide.label == 0).sum()),
                    "pos_neg_overlap": int(len(pos_keys & neg_keys)),
                    "neg_in_full_edges": int(len(neg_keys & full)),
                    "pos_in_structure": int(len(pos_keys & structure)),
                    "n_candidates": int(len(wide)),
                }
            )

        for model in LEGACY_LEARNED + HEURISTIC_MODELS:
            hist = historical[model].to_numpy(dtype=float)
            now = std_wide[model].to_numpy(dtype=float)
            auc_h, ap_h, _, _ = safe_auc_ap(std_labels, hist)
            auc_n, ap_n, _, _ = safe_auc_ap(std_labels, now)
            repro_rows.append(
                {
                    "split_seed": seed,
                    "model": model,
                    "max_abs_score_diff": float(np.max(np.abs(hist - now))),
                    "score_corr": float(np.corrcoef(hist, now)[0, 1]),
                    "auc_historical": auc_h,
                    "auc_v2": auc_n,
                    "ap_historical": ap_h,
                    "ap_v2": ap_n,
                }
            )

        labels_comm, comm_stats = detect_communities(split.n_nodes, split.structure_edges, seed=seed)
        np.save(seed_dir / "louvain_labels.npy", labels_comm)
        write_metadata(seed_dir / "community_stats.json", {**comm_stats, "train_graph_id": split.train_graph_id})

        for setting, wide in ((SETTING_STANDARD, std_wide), (SETTING_DEGREE_CORRECTED, dc_wide)):
            cn_groups = assign_cn_groups(wide.CN_count.to_numpy())
            g_metrics, g_counts = _group_eval(wide, cn_groups, CN_GROUPS, seed, setting)
            cn_metric_frames.append(g_metrics)
            cn_count_frames.append(g_counts)
            comm_values = community_group(labels_comm, wide[["source", "target"]].to_numpy())
            c_metrics, c_counts = _group_eval(wide, comm_values, COMMUNITY_GROUPS, seed, setting)
            comm_metric_frames.append(c_metrics)
            comm_count_frames.append(c_counts)
            if setting == SETTING_STANDARD:
                for comm in COMMUNITY_GROUPS:
                    for cn_name in CN_GROUPS:
                        mask = (comm_values == comm) & (cn_groups == cn_name)
                        subset = wide.loc[mask]
                        n_pos = int((subset.label == 1).sum())
                        n_neg = int((subset.label == 0).sum())
                        n_total = int(mask.sum())
                        cross_rows.append(
                            {
                                "split_seed": seed,
                                "setting": setting,
                                "community": comm,
                                "cn_group": cn_name,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                                "n_total": n_total,
                                "pos_rate": float(n_pos / n_total) if n_total else np.nan,
                            }
                        )
                        for model in MODELS:
                            auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if n_total else (np.nan, np.nan, 0, 0)
                            insufficient = n_pos < 10 or n_neg < 10 or not np.isfinite(auc)
                            cross_auc_rows.append(
                                {
                                    "split_seed": seed,
                                    "community": comm,
                                    "cn_group": cn_name,
                                    "model": model,
                                    "auc": np.nan if insufficient else auc,
                                    "ap": np.nan if insufficient else ap,
                                    "n_pos": n_pos,
                                    "n_neg": n_neg,
                                    "status": "insufficient" if insufficient else "ok",
                                }
                            )

            sources = wide.source.to_numpy()
            targets = wide.target.to_numpy()
            labels = wide.label.to_numpy()
            n_pos_total = int((labels == 1).sum())
            for k in TOPK_VALUES:
                top_sets = {}
                k_used_values = []
                for model in MODELS:
                    idx, k_used = topk_indices(wide[model].to_numpy(), sources, targets, k)
                    top_sets[model] = idx
                    k_used_values.append(k_used)
                    correct = labels[idx] == 1
                    topk_metric_rows.append(
                        {
                            "split_seed": seed,
                            "setting": setting,
                            "model": model,
                            "k_requested": k,
                            "k_used": k_used,
                            "precision": float(correct.mean()) if k_used else np.nan,
                            "recall": float(correct.sum() / n_pos_total) if n_pos_total else np.nan,
                            "n_correct": int(correct.sum()),
                        }
                    )
                k_used = k_used_values[0]
                for a in MODELS:
                    others = set()
                    for b in MODELS:
                        topk_overlap_rows.append(
                            {
                                "split_seed": seed,
                                "setting": setting,
                                "model_a": a,
                                "model_b": b,
                                "k_requested": k,
                                "k_used": k_used,
                                "overlap": overlap_at_k(top_sets[a], top_sets[b], k_used),
                            }
                        )
                        if a != b:
                            others |= set(top_sets[b].tolist())
                    unique_idx = [i for i in top_sets[a].tolist() if i not in others]
                    unique_correct = [i for i in unique_idx if labels[i] == 1]
                    unique_rows.append(
                        {
                            "split_seed": seed,
                            "setting": setting,
                            "model": a,
                            "k_requested": k,
                            "k_used": k_used,
                            "n_unique_topk": int(len(unique_idx)),
                            "n_unique_correct": int(len(unique_correct)),
                        }
                    )

        model_rows.extend(
            [
                {
                    "split_seed": seed,
                    "model": "legacy_gae_family",
                    "checkpoint_id": checkpoint_ids["GAE-dot"],
                    "val_auc": artifacts["legacy"].gae_val_auc,
                    "best_epoch": artifacts["legacy"].gae_epoch,
                    "infer_seconds_both_settings": infer_seconds,
                },
                {
                    "split_seed": seed,
                    "model": "node2vec",
                    "checkpoint_id": checkpoint_ids["node2vec"],
                    "val_auc": artifacts["node2vec"].val_auc,
                    "best_epoch": artifacts["node2vec"].config["epochs"],
                    "params": int(artifacts["node2vec"].embedding.size),
                    "infer_seconds_both_settings": infer_seconds,
                },
                {
                    "split_seed": seed,
                    "model": "Refined-GAE-adapted",
                    "checkpoint_id": checkpoint_ids["Refined-GAE-adapted"],
                    "val_auc": artifacts["refined"].val_auc,
                    "best_epoch": artifacts["refined"].best_epoch,
                    "params": refined_params(split.n_nodes, artifacts["refined"].config),
                    "infer_seconds_both_settings": infer_seconds,
                },
                {
                    "split_seed": seed,
                    "model": "OCN",
                    "checkpoint_id": checkpoint_ids["OCN"],
                    "val_auc": artifacts["ocn"].val_auc,
                    "best_epoch": artifacts["ocn"].best_epoch,
                    "params": ocn_params(split.n_nodes, artifacts["ocn"].config),
                    "infer_seconds_both_settings": infer_seconds,
                },
            ]
        )

    metrics = pd.DataFrame(metrics_rows)
    summary = _summarize(metrics, ["setting", "model"])
    delta_rows = []
    for model in MODELS:
        for seed in seeds:
            a = metrics[(metrics.split_seed == seed) & (metrics.setting == SETTING_STANDARD) & (metrics.model == model)].iloc[0]
            b = metrics[(metrics.split_seed == seed) & (metrics.setting == SETTING_DEGREE_CORRECTED) & (metrics.model == model)].iloc[0]
            delta_rows.append(
                {
                    "split_seed": seed,
                    "model": model,
                    "auc_standard": a.auc,
                    "auc_degree_corrected": b.auc,
                    "auc_delta": b.auc - a.auc,
                    "ap_standard": a.ap,
                    "ap_degree_corrected": b.ap,
                    "ap_delta": b.ap - a.ap,
                    "checkpoint_id": a.checkpoint_id,
                }
            )
    delta_per_seed = pd.DataFrame(delta_rows)
    delta_summary = []
    for model in MODELS:
        part = delta_per_seed[delta_per_seed.model == model]
        auc_mean, auc_std = mean_std(part.auc_delta)
        ap_mean, ap_std = mean_std(part.ap_delta)
        delta_summary.append(
            {"model": model, "auc_delta_mean": auc_mean, "auc_delta_std": auc_std, "ap_delta_mean": ap_mean, "ap_delta_std": ap_std}
        )
    delta_summary = pd.DataFrame(delta_summary)

    cn_metrics = pd.concat(cn_metric_frames, ignore_index=True)
    cn_counts = pd.concat(cn_count_frames, ignore_index=True)
    cn_summary = _summarize(cn_metrics, ["setting", "group", "model"])
    comm_metrics = pd.concat(comm_metric_frames, ignore_index=True)
    comm_counts = pd.concat(comm_count_frames, ignore_index=True)
    comm_summary = _summarize(comm_metrics, ["setting", "group", "model"])
    cross = pd.DataFrame(cross_rows)
    cross_auc = pd.DataFrame(cross_auc_rows)
    topk_metrics = pd.DataFrame(topk_metric_rows)
    topk_overlap = pd.DataFrame(topk_overlap_rows)
    unique = pd.DataFrame(unique_rows)
    pairing = pd.DataFrame(pairing_rows)
    repro = pd.DataFrame(repro_rows)
    integrity = pd.DataFrame(integrity_rows)
    sampling = pd.DataFrame(sampling_rows)
    endpoints = pd.concat(endpoint_frames, ignore_index=True)
    model_table = pd.DataFrame(model_rows)

    summary.to_csv(paths["tables"] / "exp1_metrics_summary_v2.csv", index=False)
    metrics.to_csv(paths["exp1"] / "metrics_per_seed.csv", index=False)
    delta_summary.to_csv(paths["tables"] / "exp1_delta_summary_v2.csv", index=False)
    delta_per_seed.to_csv(paths["exp1"] / "delta_per_seed.csv", index=False)
    pairing.to_csv(paths["tables"] / "checkpoint_pairing_checks.csv", index=False)
    cn_summary.to_csv(paths["tables"] / "cn_group_metrics_v2.csv", index=False)
    cn_metrics.to_csv(paths["exp2"] / "cn_group_metrics_per_seed.csv", index=False)
    cn_counts.to_csv(paths["exp2"] / "cn_group_counts.csv", index=False)
    comm_summary.to_csv(paths["tables"] / "community_group_metrics_v2.csv", index=False)
    comm_metrics.to_csv(paths["exp2"] / "community_group_metrics_per_seed.csv", index=False)
    comm_counts.to_csv(paths["exp2"] / "community_group_counts.csv", index=False)
    cross.to_csv(paths["tables"] / "cn_community_cross_tab.csv", index=False)
    cross_auc.to_csv(paths["exp2"] / "cn_community_auc.csv", index=False)
    topk_metrics.to_csv(paths["tables"] / "topk_metrics_v2.csv", index=False)
    topk_overlap.to_csv(paths["tables"] / "topk_overlap_v2.csv", index=False)
    unique.to_csv(paths["exp2"] / "topk_unique_correct_v2.csv", index=False)
    repro.to_csv(paths["tables"] / "v2_vs_historical_standard.csv", index=False)
    integrity.to_csv(paths["tables"] / "integrity_checks_v2.csv", index=False)
    sampling.to_csv(paths["exp1"] / "sampling_log.csv", index=False)
    endpoints.to_csv(paths["exp1"] / "endpoint_degrees.csv.gz", index=False, compression="gzip")
    model_table.to_csv(paths["tables"] / "model_runtime_v2.csv", index=False)

    degree_rows = []
    for setting in (SETTING_STANDARD, SETTING_DEGREE_CORRECTED):
        part = endpoints[endpoints.setting == setting]
        for label, name in ((1, "positive"), (0, "negative")):
            deg = part.loc[part.label == label, "degree"]
            degree_rows.append(
                {
                    "setting": setting,
                    "label": name,
                    "mean_degree": float(deg.mean()),
                    "median_degree": float(deg.median()),
                    "std_degree": float(deg.std(ddof=1)),
                }
            )
    degree_table = pd.DataFrame(degree_rows)
    degree_table.to_csv(paths["exp1"] / "degree_match_summary.csv", index=False)

    plot_degree_bias_performance(summary, paths["figures"] / "degree_bias_performance_v2.png")
    plot_degree_bias_delta(delta_summary, paths["figures"] / "degree_bias_delta_v2.png")
    plot_degree_bias_performance(summary, paths["exp1"] / "degree_bias_performance_v2.png")
    plot_degree_bias_delta(delta_summary, paths["exp1"] / "degree_bias_delta_v2.png")
    std_cn_summary = cn_summary[cn_summary.setting == SETTING_STANDARD]
    std_cn_counts = cn_counts[cn_counts.setting == SETTING_STANDARD]
    plot_cn_group_performance(std_cn_summary, std_cn_counts, paths["figures"] / "cn_group_performance_v2.png")
    plot_cn_group_performance(std_cn_summary, std_cn_counts, paths["exp2"] / "cn_group_performance_v2.png")
    plot_cn_community_heatmap(cross, paths["figures"] / "cn_community_heatmap.png")
    plot_cn_community_heatmap(cross, paths["exp2"] / "cn_community_heatmap.png")
    plot_topk_performance(topk_metrics, paths["figures"] / "topk_performance_v2.png")
    plot_topk_performance(topk_metrics, paths["exp2"] / "topk_performance_v2.png")
    plot_topk_overlap_heatmap(topk_overlap, paths["figures"] / "topk_overlap_heatmap_v2.png", SETTING_STANDARD, 100)
    plot_topk_overlap_heatmap(topk_overlap, paths["exp2"] / "topk_overlap_heatmap_v2.png", SETTING_STANDARD, 1000)

    write_diagnostics(paths, wide_store, repro, pairing, degree_table, seeds)
    manifest = {
        "dataset": DATASET_NAME,
        "data_sha256": data_sha,
        "seeds": seeds,
        "device": device,
        "models": MODELS,
        "protocol": "60/20/10/10 structure/supervised/val/test; Standard and Degree-corrected scored from one checkpoint",
        "historical_results_untouched": str(HISTORICAL_RESULTS),
        "n_seeds": len(seeds),
    }
    write_metadata(paths["root"] / "run_manifest.json", manifest)
    return {"summary": summary, "delta": delta_summary, "pairing": pairing}


def write_diagnostics(paths, wide_store, repro, pairing, degree_table, seeds) -> None:
    lines = [
        "# 历史重拟合差异诊断",
        "",
        "本轮主结果全部来自新的同一 checkpoint 配对分数。历史 Standard 分数只用于复核，不进入新的配对比较。",
        "",
        "## 1. 旧问题",
        "",
        "- 原 notebook 没有保存 checkpoint。",
        "- 第一阶段 Standard 读取历史 notebook 分数，Degree-corrected 使用同配置重拟合模型。",
        "- 第一阶段 `load_checkpoint` 丢弃了 GAE `state_dict`，只保留 eval 前向后的嵌入。",
        "- 学习模型分数是 logit / `decision_function`，不是概率。",
        "",
        "## 2. 本轮复核：v2 Standard 分数 vs 历史 Standard 分数",
        "",
        "| seed | model | max abs score diff | corr | historical AUC | v2 AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in repro.itertuples(index=False):
        lines.append(
            f"| {row.split_seed} | {row.model} | {row.max_abs_score_diff:.6g} | {row.score_corr:.6f} | {row.auc_historical:.4f} | {row.auc_v2:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 3. 可能原因",
            "",
            "- 启发式与 Struct-LR 不依赖 GAE 随机初始化，应接近逐位一致。",
            "- SVD-LR 使用 `randomized_svd(..., random_state=seed)`，通常接近一致。",
            "- GAE 训练含 dropout；即使 `torch.manual_seed(seed)`，稀疏矩阵乘法与 CPU 线程仍可能导致嵌入不完全相同。",
            "- 第一阶段已观察到 seed 328 上 GAE+Struct 最大分数差约 0.95，GAE-LR 也有较大逐边分数差，但 AUC 变化很小。",
            "- Logistic Regression 使用 `StandardScaler` + `LogisticRegression(C=1, max_iter=300, random_state=0)`。嵌入的微小变化会被标准化和线性头放大到 logit 尺度。",
            "- 推理时 GAE 处于 `eval()`，dropout 关闭；差异主要来自训练轨迹而不是推理模式。",
            "- 本轮重新训练并保存完整 `state_dict`、嵌入和分类头。Standard 与 Degree-corrected 都从该 checkpoint 推理。",
            "",
            "## 4. 配对检查",
            "",
            f"- 配对记录数：{len(pairing)}",
            f"- 同一 checkpoint：{bool(pairing.same_checkpoint.all()) if len(pairing) else False}",
            f"- 重新加载后 Standard 分数最大绝对差：{float(pairing.reload_max_abs_diff.max()) if len(pairing) else float('nan'):.6g}",
            "",
            "## 5. 度匹配残余",
            "",
            degree_table.to_string(index=False),
            "",
            "Degree-corrected 负样本端点度数应接近正样本，但拒绝已存在边之后仍可能略低。该残余会写入 findings。",
            "",
            f"诊断覆盖种子：{list(seeds)}。",
        ]
    )
    (paths["audit"] / "refit_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (paths["root"] / "refit_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Struct-LR CN=0 diagnostics on Standard candidates.
    diag = [
        "# Struct-LR 在 CN=0 组的排序诊断",
        "",
        "检查 Struct-LR 是否在 CN=0 时退化为由 L3-norm 主导的排序。不改动任何预测分数。",
        "",
    ]
    rows = []
    for seed in seeds:
        wide = wide_store[(seed, SETTING_STANDARD)]
        mask = wide.CN_count.to_numpy() == 0
        subset = wide.loc[mask]
        cn = subset.CN_count.to_numpy()
        # Reconstruct structure features for coefficient inspection.
        rows.append(
            {
                "split_seed": seed,
                "n_cn0": int(mask.sum()),
                "cn_unique": sorted(set(map(int, np.rint(cn)))),
                "spearman_struct_l3norm": float(pd.Series(subset["Struct-LR"]).corr(subset["L3-norm"], method="spearman")),
                "pearson_struct_l3norm": float(pd.Series(subset["Struct-LR"]).corr(subset["L3-norm"], method="pearson")),
                "auc_struct": float(safe_auc_ap(subset.label, subset["Struct-LR"])[0]),
                "auc_l3norm": float(safe_auc_ap(subset.label, subset["L3-norm"])[0]),
                "max_abs_cn": float(np.max(np.abs(cn))) if len(cn) else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(paths["audit"] / "struct_lr_cn0_rank.csv", index=False)
    diag.append(table.to_string(index=False))
    diag.extend(
        [
            "",
            "## 实现核对",
            "",
            "- Struct-LR 输入是 `log1p(CN)`, `log1p(RA)`, `log1p(L3-norm)`，并经过 `StandardScaler`。",
            "- 当 CN=0 时，训练图上 RA 也恒为 0，因为 RA 只在共同邻居上按 1/degree 求和。",
            "- 因此 CN=0 子集里，未标准化前两个特征为常数 0，标准化后仍为常数；排序只能随 `log1p(L3-norm)` 的单调变换变化。",
            "- 若 Logistic Regression 对 L3-norm 的系数为正，Struct-LR 与 L3-norm 在 CN=0 上应给出几乎相同的排序；AUC 接近但不要求逐边分数相等。",
            "- 并列分数按 source、target 升序打破，但 AUC 本身不依赖该 Top-K 规则。",
            "- 本诊断使用与主实验相同的 Standard 候选集合。",
        ]
    )
    # Coefficient signs from saved legacy heads.
    coef_lines = ["", "## 各 seed 的 Struct-LR 系数", ""]
    for seed in seeds:
        models = load_legacy_checkpoint(paths["checkpoints"] / f"seed_{seed}" / "legacy.pkl")
        lr = models.struct_head.named_steps["logisticregression"]
        scaler = models.struct_head.named_steps["standardscaler"]
        coef_lines.append(
            f"- seed {seed}: coef={lr.coef_.ravel().tolist()}, intercept={float(lr.intercept_[0]):.6f}, "
            f"scaler_mean={scaler.mean_.tolist()}, scaler_scale={scaler.scale_.tolist()}"
        )
    diag.extend(coef_lines)
    text = "\n".join(diag) + "\n"
    (paths["audit"] / "struct_lr_cn0_diagnostics.md").write_text(text, encoding="utf-8")
    (paths["root"] / "struct_lr_cn0_diagnostics.md").write_text(text, encoding="utf-8")
