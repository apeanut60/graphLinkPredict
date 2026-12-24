"""Uniform vs node-centric missing structure edges with a fixed test task."""

from __future__ import annotations

import time

import networkx as nx
import numpy as np
import pandas as pd

from lp_analysis.data import SplitData, adjacency_from_edges, orient_pairs, split_edges
from lp_analysis.features import StructuralFeatures
from lp_analysis.metrics import safe_auc_ap
from lp_v2.legacy import fit_legacy, score_legacy
from lp_v2.node2vec import fit_node2vec
from lp_v2.ocn import fit_ocn
from lp_v2.refined_gae import fit_refined_gae

from .config import (
    DEFAULT_SEEDS,
    MISSING_KEEP_FRACTION,
    NODE_CENTRIC_NODE_FRACTION,
    PHASE2_ROOT,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
)
from .data import load_dataset
from .protocol import build_eval_candidates, score_ocn_union_context
from .train_eval import load_facebook_phase1_artifacts


def _visible_split(base: SplitData, kept_edges: np.ndarray) -> SplitData:
    adjacency = adjacency_from_edges(base.n_nodes, kept_edges)
    degrees = np.asarray(adjacency.sum(1)).ravel().astype(np.int64)
    return SplitData(
        seed=base.seed,
        n_nodes=base.n_nodes,
        full_edges=base.full_edges,
        structure_edges=orient_pairs(kept_edges),
        train_pos=base.train_pos,
        train_neg=base.train_neg,
        val_pos=base.val_pos,
        val_neg=base.val_neg,
        test_pos=base.test_pos,
        test_neg=base.test_neg,
        adjacency=adjacency,
        degrees=degrees,
    )


def sample_uniform(structure_edges: np.ndarray, n_keep: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(len(structure_edges), size=n_keep, replace=False)
    return structure_edges[np.sort(idx)]


def sample_node_centric(structure_edges: np.ndarray, n_nodes: int, n_keep: int, rng: np.random.Generator):
    n_select = max(1, int(round(NODE_CENTRIC_NODE_FRACTION * n_nodes)))
    selected = np.sort(rng.choice(n_nodes, size=n_select, replace=False))
    selected_set = set(map(int, selected))
    incident = []
    other = []
    for i, (u, v) in enumerate(structure_edges):
        if int(u) in selected_set or int(v) in selected_set:
            incident.append(i)
        else:
            other.append(i)
    n_remove = len(structure_edges) - n_keep
    remove = []
    incident = np.asarray(incident, dtype=int)
    other = np.asarray(other, dtype=int)
    rng.shuffle(incident)
    rng.shuffle(other)
    take_incident = min(n_remove, len(incident))
    remove.extend(incident[:take_incident].tolist())
    remain = n_remove - take_incident
    if remain:
        remove.extend(other[:remain].tolist())
    keep_mask = np.ones(len(structure_edges), dtype=bool)
    keep_mask[np.asarray(remove, dtype=int)] = False
    return structure_edges[keep_mask], selected, int(take_incident), int(remain)


def graph_stats(n_nodes, edges, test_pairs, features: StructuralFeatures):
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in edges)
    degrees = np.array([graph.degree(i) for i in range(n_nodes)])
    cn = features.common_neighbors(test_pairs)
    return {
        "n_edges": int(len(edges)),
        "n_isolates": int((degrees == 0).sum()),
        "n_components": int(nx.number_connected_components(graph)),
        "degree_mean": float(degrees.mean()),
        "cn0_rate": float((cn == 0).mean()),
        "degrees": degrees,
    }


def _selected_configs(dataset: str, seed: int):
    if dataset == "Facebook":
        art = load_facebook_phase1_artifacts(seed)
        return art["node2vec"].config, art["refined"].config, art["ocn"].config
    import json
    from pathlib import Path

    meta = json.loads((PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}" / "train_meta.json").read_text())
    return meta["node2vec_config"], meta["refined_config"], meta["ocn_config"]


def run_missingness(datasets=("Facebook", "LastFM"), device: str = "cpu"):
    metric_rows = []
    struct_rows = []
    for dataset_name in datasets:
        dataset = load_dataset(dataset_name)
        for seed in DEFAULT_SEEDS:
            base = split_edges(dataset["n_nodes"], dataset["edges"], seed)
            n_keep = int(round(MISSING_KEEP_FRACTION * len(base.structure_edges)))
            cand = build_eval_candidates(base)
            n2v_cfg, refined_cfg, ocn_cfg = _selected_configs(dataset_name, seed)
            conditions = {}
            rng_u = np.random.default_rng(seed + 101)
            conditions["uniform"] = (sample_uniform(base.structure_edges, n_keep, rng_u), None, 0, 0)
            rng_n = np.random.default_rng(seed + 202)
            kept, selected, n_inc, n_extra = sample_node_centric(
                base.structure_edges, base.n_nodes, n_keep, rng_n
            )
            conditions["node_centric"] = (kept, selected, n_inc, n_extra)
            for cond, (kept_edges, selected, n_inc, n_extra) in conditions.items():
                if len(kept_edges) != n_keep:
                    raise AssertionError(f"{dataset_name} {seed} {cond} keep count {len(kept_edges)} != {n_keep}")
                split = _visible_split(base, kept_edges)
                features = StructuralFeatures(split.adjacency)
                stats = graph_stats(split.n_nodes, split.structure_edges, cand["standard_pairs"], features)
                struct_rows.append(
                    {
                        "dataset": dataset_name,
                        "seed": seed,
                        "condition": cond,
                        "keep_fraction": MISSING_KEEP_FRACTION,
                        "n_keep": n_keep,
                        "n_structure_original": int(len(base.structure_edges)),
                        "selected_node_fraction": NODE_CENTRIC_NODE_FRACTION if cond == "node_centric" else 0.0,
                        "n_selected_nodes": 0 if selected is None else int(len(selected)),
                        "removed_incident": n_inc,
                        "removed_nonincident": n_extra,
                        "n_isolates": stats["n_isolates"],
                        "n_components": stats["n_components"],
                        "degree_mean": stats["degree_mean"],
                        "standard_cn0_rate": stats["cn0_rate"],
                    }
                )
                print(f"[missingness] {dataset_name} seed={seed} {cond} keep={n_keep}", flush=True)
                t0 = time.perf_counter()
                n2v = fit_node2vec(split, n2v_cfg)
                refined = fit_refined_gae(split, refined_cfg, device=device)
                ocn = fit_ocn(split, {**ocn_cfg, "variant": ocn_cfg.get("variant", "full")}, device=device)
                legacy = fit_legacy(split, features, device=device)
                train_seconds = time.perf_counter() - t0
                std_non = {name: features.transform(cand["standard_pairs"])[name].to_numpy() for name in ["RA"]}
                dc_non = {name: features.transform(cand["dc_pairs"])[name].to_numpy() for name in ["RA"]}
                std_legacy = score_legacy(legacy, features, cand["standard_pairs"])
                dc_legacy = score_legacy(legacy, features, cand["dc_pairs"])
                std_ocn, dc_ocn, _, _ = score_ocn_union_context(ocn, cand["standard_pairs"], cand["dc_pairs"], split.n_nodes)
                scores = {
                    SETTING_STANDARD: {
                        "RA": std_non["RA"],
                        "node2vec": n2v.predict(cand["standard_pairs"]),
                        "Refined-GAE-adapted": refined.predict(cand["standard_pairs"]),
                        "OCN": std_ocn,
                        "Struct-LR": std_legacy["Struct-LR"],
                        "GAE-dot": std_legacy["GAE-dot"],
                    },
                    SETTING_DEGREE_CORRECTED: {
                        "RA": dc_non["RA"],
                        "node2vec": n2v.predict(cand["dc_pairs"]),
                        "Refined-GAE-adapted": refined.predict(cand["dc_pairs"]),
                        "OCN": dc_ocn,
                        "Struct-LR": dc_legacy["Struct-LR"],
                        "GAE-dot": dc_legacy["GAE-dot"],
                    },
                }
                labels = {SETTING_STANDARD: cand["standard_labels"], SETTING_DEGREE_CORRECTED: cand["dc_labels"]}
                for setting, model_scores in scores.items():
                    for model, values in model_scores.items():
                        auc, ap, n_pos, n_neg = safe_auc_ap(labels[setting], values)
                        metric_rows.append(
                            {
                                "dataset": dataset_name,
                                "split_seed": seed,
                                "setting": setting,
                                "condition": cond,
                                "model": model,
                                "auc": auc,
                                "ap": ap,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                                "train_seconds": train_seconds,
                                "cn0_rate": stats["cn0_rate"],
                            }
                        )
                ckpt_dir = PHASE2_ROOT / "checkpoints" / dataset_name / f"seed_{seed}" / "missingness" / cond
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                n2v.save_checkpoint(ckpt_dir / "node2vec.pkl")
                refined.save_checkpoint(ckpt_dir / "refined_gae.pt")
                ocn.save_checkpoint(ckpt_dir / "ocn.pt")
    metrics = pd.DataFrame(metric_rows)
    structure = pd.DataFrame(struct_rows)
    out = PHASE2_ROOT / "missingness"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "missingness_metrics.csv", index=False)
    structure.to_csv(out / "missingness_structure.csv", index=False)
    return metrics, structure
