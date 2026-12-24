"""Louvain communities on the train/structure graph only."""

from __future__ import annotations

import networkx as nx
import numpy as np
from networkx.algorithms.community import louvain_communities, modularity

from .config import LOUVAIN_RESOLUTION, LOUVAIN_THRESHOLD


def detect_communities(n_nodes: int, structure_edges: np.ndarray, seed: int):
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in structure_edges)
    communities = louvain_communities(
        graph,
        weight=None,
        resolution=LOUVAIN_RESOLUTION,
        threshold=LOUVAIN_THRESHOLD,
        seed=seed,
    )
    labels = np.full(n_nodes, -1, dtype=int)
    for cid, members in enumerate(communities):
        for node in members:
            labels[int(node)] = cid
    if (labels < 0).any():
        missing = np.flatnonzero(labels < 0)
        raise RuntimeError(f"Louvain left unlabeled nodes: {missing[:10]}")
    sizes = np.bincount(labels)
    q = float(modularity(graph, communities))
    stats = {
        "algorithm": "networkx.louvain_communities",
        "resolution": LOUVAIN_RESOLUTION,
        "threshold": LOUVAIN_THRESHOLD,
        "seed": int(seed),
        "n_communities": int(len(communities)),
        "modularity": q,
        "size_min": int(sizes.min()),
        "size_max": int(sizes.max()),
        "size_median": float(np.median(sizes)),
        "n_singleton": int((sizes == 1).sum()),
        "n_nodes": int(n_nodes),
        "n_structure_edges": int(len(structure_edges)),
    }
    return labels, stats


def community_group(labels: np.ndarray, edges: np.ndarray) -> np.ndarray:
    same = labels[edges[:, 0]] == labels[edges[:, 1]]
    return np.where(same, "intra", "inter")
