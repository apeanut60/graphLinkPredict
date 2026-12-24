"""Load Facebook edges and reconstruct the notebook train/val/test splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .config import (
    DATA_PATH,
    N_EDGES_EXPECTED,
    N_NODES_EXPECTED,
    SPLIT_FRACTIONS,
)


def canonical_pairs(edges: np.ndarray) -> np.ndarray:
    """Return unique undirected pairs with source < target and no self-loops."""
    edges = np.asarray(edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must have shape (m, 2)")
    ordered = np.sort(edges, axis=1)
    ordered = ordered[ordered[:, 0] != ordered[:, 1]]
    if len(ordered) == 0:
        return ordered.reshape(0, 2)
    return np.unique(ordered, axis=0)


def orient_pairs(edges: np.ndarray) -> np.ndarray:
    """Force source < target without changing row order."""
    edges = np.asarray(edges, dtype=np.int64)
    if len(edges) == 0:
        return edges.reshape(0, 2)
    return np.sort(edges, axis=1)


def pair_keys(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    edges = np.asarray(edges, dtype=np.int64)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    return lo * n_nodes + hi


def pair_key(u: int, v: int, n_nodes: int) -> int:
    a, b = (u, v) if u < v else (v, u)
    return int(a * n_nodes + b)


def load_facebook_edges(path=DATA_PATH):
    raw = np.loadtxt(path, dtype=np.int64)
    nodes, inverse = np.unique(raw.ravel(), return_inverse=True)
    remapped = inverse.reshape(-1, 2)
    edges = canonical_pairs(remapped)
    n_nodes = int(len(nodes))
    if (n_nodes, len(edges)) != (N_NODES_EXPECTED, N_EDGES_EXPECTED):
        raise ValueError(
            f"Unexpected Facebook size {(n_nodes, len(edges))}; "
            f"expected {(N_NODES_EXPECTED, N_EDGES_EXPECTED)}"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return n_nodes, edges, nodes, digest


def negative_sample(n_nodes: int, n_needed: int, used: set[int], rng: np.random.Generator) -> np.ndarray:
    """Reproduce the notebook uniform node-id negative sampler."""
    out = []
    while len(out) < n_needed:
        draw = np.sort(rng.integers(n_nodes, size=(max(1000, 2 * (n_needed - len(out))), 2)), axis=1)
        for u, v in draw:
            key = int(u * n_nodes + v)
            if u == v or key in used:
                continue
            used.add(key)
            out.append((int(u), int(v)))
            if len(out) == n_needed:
                break
    return np.asarray(out, dtype=np.int64)


def adjacency_from_edges(n_nodes: int, edges: np.ndarray) -> sp.csr_matrix:
    edges = canonical_pairs(edges)
    if len(edges) == 0:
        return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    u, v = edges.T
    data = np.ones(2 * len(edges), dtype=np.float32)
    return sp.csr_matrix((data, (np.r_[u, v], np.r_[v, u])), shape=(n_nodes, n_nodes))


@dataclass
class SplitData:
    seed: int
    n_nodes: int
    full_edges: np.ndarray
    structure_edges: np.ndarray
    train_pos: np.ndarray
    train_neg: np.ndarray
    val_pos: np.ndarray
    val_neg: np.ndarray
    test_pos: np.ndarray
    test_neg: np.ndarray
    adjacency: sp.csr_matrix
    degrees: np.ndarray

    @property
    def train_graph_id(self) -> str:
        payload = np.ascontiguousarray(self.structure_edges).tobytes()
        digest = hashlib.sha256(payload).hexdigest()[:16]
        return f"structure_seed{self.seed}_{digest}"


def split_edges(n_nodes: int, edges: np.ndarray, seed: int) -> SplitData:
    """Match notebook split(): 60/20/10/10 unique undirected edges, then 1:1 negatives."""
    rng = np.random.default_rng(seed)
    shuffled = edges[rng.permutation(len(edges))]
    cuts = [int(frac * len(edges)) for frac in SPLIT_FRACTIONS]
    structure, train_pos, val_pos, test_pos = np.split(shuffled, cuts)
    adjacency = adjacency_from_edges(n_nodes, structure)
    used = set(map(int, pair_keys(edges, n_nodes)))
    negatives = {}
    for name, positives in (("train", train_pos), ("val", val_pos), ("test", test_pos)):
        negatives[name] = negative_sample(n_nodes, len(positives), used, rng)
        if adjacency[positives[:, 0], positives[:, 1]].sum() != 0:
            raise RuntimeError(f"{name} positives leaked into the structure graph")
        if adjacency[negatives[name][:, 0], negatives[name][:, 1]].sum() != 0:
            raise RuntimeError(f"{name} negatives overlap the structure graph")
    degrees = np.asarray(adjacency.sum(1)).ravel().astype(np.int64)
    return SplitData(
        seed=seed,
        n_nodes=n_nodes,
        full_edges=edges,
        structure_edges=orient_pairs(structure),
        train_pos=orient_pairs(train_pos),
        train_neg=orient_pairs(negatives["train"]),
        val_pos=orient_pairs(val_pos),
        val_neg=orient_pairs(negatives["val"]),
        test_pos=orient_pairs(test_pos),
        test_neg=orient_pairs(negatives["test"]),
        adjacency=adjacency,
        degrees=degrees,
    )


def stack_labeled(positives: np.ndarray, negatives: np.ndarray):
    pairs = np.vstack([positives, negatives])
    labels = np.r_[np.ones(len(positives), dtype=int), np.zeros(len(negatives), dtype=int)]
    return pairs, labels
