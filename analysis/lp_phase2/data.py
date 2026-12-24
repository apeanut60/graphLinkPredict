"""Unified Facebook / LastFM topology loaders and quality checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from lp_analysis.data import canonical_pairs, split_edges

from .config import (
    DATA_FACEBOOK,
    DATA_LASTFM_EDGES,
    FACEBOOK_EXPECTED,
    LASTFM_EXPECTED,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_facebook():
    raw = np.loadtxt(DATA_FACEBOOK, dtype=np.int64)
    return _finalize("Facebook", raw, DATA_FACEBOOK, FACEBOOK_EXPECTED, directed_file=False)


def load_lastfm():
    frame = pd.read_csv(DATA_LASTFM_EDGES)
    raw = frame.iloc[:, :2].to_numpy(dtype=np.int64)
    return _finalize("LastFM", raw, DATA_LASTFM_EDGES, LASTFM_EXPECTED, directed_file=False)


def load_dataset(name: str):
    if name.lower() in {"facebook", "fb"}:
        return load_facebook()
    if name.lower() in {"lastfm", "lastfm_asia", "lastfm-asia"}:
        return load_lastfm()
    raise ValueError(f"Unknown dataset: {name}")


def _finalize(name: str, raw: np.ndarray, path: Path, expected: tuple[int, int], directed_file: bool):
    raw = np.asarray(raw, dtype=np.int64)
    n_raw_rows = int(len(raw))
    n_self = int((raw[:, 0] == raw[:, 1]).sum())
    nodes, inverse = np.unique(raw.ravel(), return_inverse=True)
    remapped = inverse.reshape(-1, 2)
    edges = canonical_pairs(remapped)
    n_nodes = int(len(nodes))
    n_dup = int(n_raw_rows - n_self - len(edges))
    if (n_nodes, len(edges)) != expected:
        raise ValueError(f"{name} size {(n_nodes, len(edges))} != expected {expected}")
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in edges)
    degrees = np.array([graph.degree(i) for i in range(n_nodes)], dtype=np.int64)
    components = list(nx.connected_components(graph))
    stats = {
        "dataset": name,
        "path": str(path),
        "sha256": _sha256(path),
        "n_raw_rows": n_raw_rows,
        "n_nodes_raw_unique": n_nodes,
        "original_id_min": int(nodes.min()),
        "original_id_max": int(nodes.max()),
        "original_ids_contiguous": bool(np.array_equal(nodes, np.arange(nodes.min(), nodes.max() + 1))),
        "n_self_loops_removed": n_self,
        "n_duplicate_or_reverse_removed": max(0, n_dup),
        "n_undirected_edges": int(len(edges)),
        "n_isolates": int((degrees == 0).sum()),
        "n_degree_1": int((degrees == 1).sum()),
        "degree_min": int(degrees.min()),
        "degree_max": int(degrees.max()),
        "degree_mean": float(degrees.mean()),
        "degree_median": float(np.median(degrees)),
        "n_components": int(len(components)),
        "lcc_size": int(max(len(c) for c in components)),
        "average_clustering": float(nx.average_clustering(graph)),
        "transitivity": float(nx.transitivity(graph)),
        "density": float(nx.density(graph)),
        "kept_isolates": True,
        "kept_all_components": True,
        "used_node_attributes": False,
        "used_node_labels": False,
        "directed_file": directed_file,
        "preprocessing": "remap unique IDs; canonicalize undirected edges; drop self-loops and duplicates; keep isolates and all components",
    }
    return {
        "name": name,
        "n_nodes": n_nodes,
        "edges": edges,
        "original_ids": nodes,
        "degrees": degrees,
        "stats": stats,
        "sha256": stats["sha256"],
    }


def split_quality(dataset: dict, seed: int) -> dict:
    split = split_edges(dataset["n_nodes"], dataset["edges"], seed)
    graph = nx.Graph()
    graph.add_nodes_from(range(split.n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in split.structure_edges)
    degrees = split.degrees
    from lp_analysis.features import StructuralFeatures

    features = StructuralFeatures(split.adjacency, katz=False)
    test_cn = features.common_neighbors(np.vstack([split.test_pos, split.test_neg]))
    return {
        "dataset": dataset["name"],
        "seed": seed,
        "n_structure": int(len(split.structure_edges)),
        "n_train_pos": int(len(split.train_pos)),
        "n_val_pos": int(len(split.val_pos)),
        "n_test_pos": int(len(split.test_pos)),
        "structure_isolates": int((degrees == 0).sum()),
        "structure_degree_1": int((degrees == 1).sum()),
        "structure_components": int(nx.number_connected_components(graph)),
        "test_standard_cn0_rate": float((test_cn == 0).mean()),
        "test_pos_cn0_rate": float((features.common_neighbors(split.test_pos) == 0).mean()),
        "test_neg_cn0_rate": float((features.common_neighbors(split.test_neg) == 0).mean()),
        "degree_corrected_feasible": bool((degrees > 0).any()),
    }
