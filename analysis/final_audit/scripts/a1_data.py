"""A1: recompute dataset/split statistics and information-boundary checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx

from common import (
    AUDIT,
    DATASETS,
    SEEDS,
    candidate_dir,
    ensure_dir,
    pair_keys,
    write_csv,
    write_json,
)
from lp_analysis.data import pair_keys as lib_pair_keys
from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_phase2.data import load_dataset


OUT = AUDIT / "data_integrity"


def graph_stats(name: str, n_nodes: int, edges: np.ndarray, extra: dict | None = None) -> dict:
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in edges)
    degrees = np.array([graph.degree(i) for i in range(n_nodes)], dtype=np.int64)
    n_self = int(np.sum(edges[:, 0] == edges[:, 1])) if len(edges) else 0
    canon = np.sort(edges, axis=1) if len(edges) else edges
    n_dup = int(len(canon) - len(np.unique(canon, axis=0))) if len(canon) else 0
    components = list(nx.connected_components(graph))
    row = {
        "name": name,
        "n_nodes": int(n_nodes),
        "n_edges": int(len(edges)),
        "n_self_loops": n_self,
        "n_duplicate_undirected": n_dup,
        "n_components": int(len(components)),
        "lcc_size": int(max((len(c) for c in components), default=0)),
        "degree_mean": float(degrees.mean()) if n_nodes else np.nan,
        "degree_median": float(np.median(degrees)) if n_nodes else np.nan,
        "degree_min": int(degrees.min()) if n_nodes else 0,
        "degree_max": int(degrees.max()) if n_nodes else 0,
        "n_isolates": int((degrees == 0).sum()),
        "density": float(nx.density(graph)),
        "average_clustering": float(nx.average_clustering(graph)),
        "transitivity": float(nx.transitivity(graph)),
    }
    if extra:
        row.update(extra)
    return row


def split_checks(dataset: str, seed: int, full_edges: np.ndarray, n_nodes: int) -> dict:
    split = split_edges(n_nodes, full_edges, seed)
    parts = {
        "structure": split.structure_edges,
        "train": split.train_pos,
        "val": split.val_pos,
        "test": split.test_pos,
    }
    keys = {name: set(map(int, pair_keys(arr, n_nodes))) for name, arr in parts.items()}
    full_keys = set(map(int, pair_keys(full_edges, n_nodes)))
    union = set().union(*keys.values())
    pairwise_overlap = {}
    names = list(keys)
    disjoint = True
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            n_overlap = len(keys[left] & keys[right])
            pairwise_overlap[f"{left}_{right}"] = n_overlap
            if n_overlap:
                disjoint = False
    structure_keys = keys["structure"]
    test_in_structure = len(keys["test"] & structure_keys)
    val_in_structure = len(keys["val"] & structure_keys)
    train_in_structure = len(keys["train"] & structure_keys)
    frozen = np.load(candidate_dir(dataset, seed) / "candidates.npz")
    frozen_match = {
        "structure_equal": bool(np.array_equal(np.sort(frozen["structure_edges"], axis=0), np.sort(split.structure_edges, axis=0)))
        if len(frozen["structure_edges"]) == len(split.structure_edges)
        else False,
        "test_pos_equal_as_set": set(map(int, pair_keys(frozen["test_pos"], n_nodes))) == keys["test"],
        "val_pos_equal_as_set": set(map(int, pair_keys(frozen["val_pos"], n_nodes))) == keys["val"],
        "train_pos_equal_as_set": set(map(int, pair_keys(frozen["train_pos"], n_nodes))) == keys["train"],
        "test_neg_equal_as_set": set(map(int, pair_keys(frozen["test_neg"], n_nodes)))
        == set(map(int, pair_keys(split.test_neg, n_nodes))),
    }
    n_edges = len(full_edges)
    expected = {
        "structure": int(0.6 * n_edges),
        "train": int(0.8 * n_edges) - int(0.6 * n_edges),
        "val": int(0.9 * n_edges) - int(0.8 * n_edges),
        "test": n_edges - int(0.9 * n_edges),
    }
    counts_ok = (
        len(split.structure_edges) == expected["structure"]
        and len(split.train_pos) == expected["train"]
        and len(split.val_pos) == expected["val"]
        and len(split.test_pos) == expected["test"]
    )
    features = StructuralFeatures(split.adjacency)
    test_pos_cn = features.common_neighbors(split.test_pos)
    isolate_end = ((split.degrees[split.test_pos[:, 0]] == 0) | (split.degrees[split.test_pos[:, 1]] == 0)).mean()
    return {
        "dataset": dataset,
        "seed": seed,
        "n_structure": int(len(split.structure_edges)),
        "n_train_pos": int(len(split.train_pos)),
        "n_val_pos": int(len(split.val_pos)),
        "n_test_pos": int(len(split.test_pos)),
        "expected_structure": expected["structure"],
        "expected_train": expected["train"],
        "expected_val": expected["val"],
        "expected_test": expected["test"],
        "counts_match_60_20_10_10": bool(counts_ok),
        "pairwise_disjoint": bool(disjoint),
        "union_equals_full": union == full_keys,
        "n_union": int(len(union)),
        "n_full": int(len(full_keys)),
        "test_edges_in_structure": int(test_in_structure),
        "val_edges_in_structure": int(val_in_structure),
        "train_edges_in_structure": int(train_in_structure),
        "structure_isolates": int((split.degrees == 0).sum()),
        "test_pos_isolate_endpoint_rate": float(isolate_end),
        "test_pos_cn0_rate": float((test_pos_cn == 0).mean()),
        **{f"overlap_{k}": v for k, v in pairwise_overlap.items()},
        **{f"frozen_{k}": v for k, v in frozen_match.items()},
        "lib_pair_keys_consistent": bool(
            np.array_equal(pair_keys(split.test_pos, n_nodes), lib_pair_keys(split.test_pos, n_nodes))
        ),
    }


def information_boundary_rows() -> list[dict]:
    return [
        {
            "component": "known-edge exclusion",
            "uses_full_known_edges": True,
            "enters_features_or_message_passing": False,
            "code": "lp_analysis/sampling.py:known_edge_keys; lp_phase3/candidates.py freeze_candidates",
            "verdict": "allowed_for_false_negative_exclusion",
        },
        {
            "component": "CN/RA/L3/L3-norm/Katz",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_analysis/features.py StructuralFeatures(split.adjacency)",
            "verdict": "structure_graph_only",
        },
        {
            "component": "SVD-LR",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_analysis/models.py randomized_svd(split.adjacency)",
            "verdict": "structure_graph_only",
        },
        {
            "component": "node2vec walks",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_v2/node2vec.py generate_walks(..., split.structure_edges)",
            "verdict": "structure_graph_only",
        },
        {
            "component": "GAE / GAE-dot / GAE-LR / GAE+Struct / Struct-LR",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_analysis/models.py train_gae(split.adjacency); StructuralFeatures(split.adjacency)",
            "verdict": "structure_graph_only",
        },
        {
            "component": "Refined-GAE-adapted",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_v2/refined_gae.py fit_refined_gae(split.adjacency)",
            "verdict": "structure_graph_only",
        },
        {
            "component": "OCN encoder and CN construction",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": True,
            "code": "lp_v2/ocn.py fit_ocn/predict using split.adjacency",
            "verdict": "structure_graph_only",
        },
        {
            "component": "Louvain communities",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": False,
            "code": "lp_analysis/community.py detect_communities(structure_edges)",
            "verdict": "structure_graph_only_diagnostic",
        },
        {
            "component": "StandardScaler / logistic heads",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": False,
            "code": "lp_analysis/models.py fit_head on train pairs; lp_phase3/fusion.py scaler.fit(x_train)",
            "verdict": "train_pairs_only",
        },
        {
            "component": "validation hyperparameter selection",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": False,
            "code": "node2vec/refined/OCN select by validation Standard ROC-AUC",
            "verdict": "validation_only",
        },
        {
            "component": "OCN validation context vs test Context B",
            "uses_full_known_edges": False,
            "enters_features_or_message_passing": False,
            "code": "val_union = val Standard/DC/DM; test_union = Standard/DC/DM/Hard-CN/Hard-Path",
            "verdict": "contexts_differ_by_design",
        },
    ]


def main() -> None:
    ensure_dir(OUT)
    full_rows = []
    structure_rows = []
    split_rows = []
    datasets = {}
    for name in DATASETS:
        data = load_dataset(name)
        datasets[name] = data
        extra = {
            "sha256": data["sha256"],
            "path": data["stats"]["path"],
            "n_raw_rows": data["stats"]["n_raw_rows"],
            "n_self_loops_removed": data["stats"]["n_self_loops_removed"],
            "n_duplicate_or_reverse_removed": data["stats"]["n_duplicate_or_reverse_removed"],
        }
        full_rows.append(graph_stats(name, data["n_nodes"], data["edges"], extra))
        for seed in SEEDS:
            split = split_edges(data["n_nodes"], data["edges"], seed)
            structure_rows.append(
                graph_stats(
                    f"{name}_structure_seed{seed}",
                    data["n_nodes"],
                    split.structure_edges,
                    {"dataset": name, "seed": seed, "graph": "structure"},
                )
            )
            split_rows.append(split_checks(name, seed, data["edges"], data["n_nodes"]))

    write_csv(OUT / "full_graph_stats.csv", pd.DataFrame(full_rows))
    write_csv(OUT / "structure_graph_stats.csv", pd.DataFrame(structure_rows))
    write_csv(OUT / "split_integrity.csv", pd.DataFrame(split_rows))
    write_csv(OUT / "information_boundary.csv", pd.DataFrame(information_boundary_rows()))

    split_df = pd.DataFrame(split_rows)
    summary = {
        "facebook_nodes_edges": [full_rows[0]["n_nodes"], full_rows[0]["n_edges"]],
        "lastfm_nodes_edges": [full_rows[1]["n_nodes"], full_rows[1]["n_edges"]],
        "facebook_sha256": full_rows[0]["sha256"],
        "lastfm_sha256": full_rows[1]["sha256"],
        "all_splits_disjoint": bool(split_df["pairwise_disjoint"].all()),
        "all_unions_equal_full": bool(split_df["union_equals_full"].all()),
        "no_test_or_val_in_structure": bool(
            (split_df["test_edges_in_structure"] == 0).all() and (split_df["val_edges_in_structure"] == 0).all()
        ),
        "all_frozen_splits_match": bool(
            split_df[
                [
                    "frozen_structure_equal",
                    "frozen_test_pos_equal_as_set",
                    "frozen_val_pos_equal_as_set",
                    "frozen_train_pos_equal_as_set",
                    "frozen_test_neg_equal_as_set",
                ]
            ]
            .all()
            .all()
        ),
        "facebook_mean_degree": full_rows[0]["degree_mean"],
        "lastfm_mean_degree": full_rows[1]["degree_mean"],
        "facebook_average_clustering": full_rows[0]["average_clustering"],
        "lastfm_average_clustering": full_rows[1]["average_clustering"],
    }
    write_json(OUT / "data_integrity_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
