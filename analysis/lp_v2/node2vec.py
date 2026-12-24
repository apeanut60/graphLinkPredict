"""node2vec with second-order biased walks, skip-gram, and a logistic head.

Walks use only the Structure Graph. The original transition rule is:

- return to the previous node: unnormalized weight 1/p
- neighbor of the previous node: weight 1
- otherwise: weight 1/q
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lp_analysis.data import SplitData, stack_labeled

from .config import NODE2VEC_FIXED


def adjacency_lists(n_nodes: int, edges: np.ndarray) -> list[np.ndarray]:
    buckets: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in np.asarray(edges, dtype=np.int64):
        buckets[int(u)].append(int(v))
        buckets[int(v)].append(int(u))
    return [np.asarray(sorted(set(items)), dtype=np.int64) for items in buckets]


def transition_weights(neighbors: np.ndarray, prev: int, neighbor_sets: list[set[int]], p: float, q: float) -> np.ndarray:
    prev_neighbors = neighbor_sets[prev]
    weights = np.empty(len(neighbors), dtype=np.float64)
    for i, dst in enumerate(neighbors.tolist()):
        if dst == prev:
            weights[i] = 1.0 / p
        elif dst in prev_neighbors:
            weights[i] = 1.0
        else:
            weights[i] = 1.0 / q
    total = weights.sum()
    if total <= 0:
        raise RuntimeError("Non-positive node2vec transition mass")
    return weights / total


def _sorted_membership(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if len(reference) == 0 or len(query) == 0:
        return np.zeros(len(query), dtype=bool)
    idx = np.searchsorted(reference, query)
    idx = np.minimum(idx, len(reference) - 1)
    return reference[idx] == query


def transition_weights_fast(neighbors: np.ndarray, prev: int, prev_neighbors: np.ndarray, p: float, q: float) -> np.ndarray:
    weights = np.full(len(neighbors), 1.0 / q, dtype=np.float64)
    weights[_sorted_membership(neighbors, prev_neighbors)] = 1.0
    weights[neighbors == prev] = 1.0 / p
    total = float(weights.sum())
    if total <= 0:
        raise RuntimeError("Non-positive node2vec transition mass")
    return weights / total


def _sample_neighbor(neighbors: np.ndarray, probs: np.ndarray, rng: np.random.Generator) -> int:
    cdf = np.cumsum(probs)
    draw = float(rng.random()) * float(cdf[-1])
    return int(neighbors[min(int(np.searchsorted(cdf, draw, side="left")), len(neighbors) - 1)])


def simulate_walk(
    start: int,
    neighbors: list[np.ndarray],
    neighbor_sets: list[set[int]],
    p: float,
    q: float,
    walk_length: int,
    rng: np.random.Generator,
) -> list[int]:
    walk = [int(start)]
    if len(neighbors[start]) == 0 or walk_length <= 1:
        return walk
    first = int(rng.choice(neighbors[start]))
    walk.append(first)
    while len(walk) < walk_length:
        cur = walk[-1]
        prev = walk[-2]
        nbrs = neighbors[cur]
        if len(nbrs) == 0:
            break
        probs = transition_weights(nbrs, prev, neighbor_sets, p, q)
        walk.append(int(rng.choice(nbrs, p=probs)))
    return walk


def generate_walks(
    n_nodes: int,
    edges: np.ndarray,
    p: float,
    q: float,
    walk_length: int,
    num_walks: int,
    seed: int,
) -> list[list[int]]:
    neighbors = adjacency_lists(n_nodes, edges)
    rng = np.random.default_rng(seed)
    walks: list[list[int]] = []
    nodes = np.arange(n_nodes, dtype=np.int64)
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start in nodes.tolist():
            walk = [int(start)]
            if len(neighbors[start]) == 0 or walk_length <= 1:
                walks.append(walk)
                continue
            walk.append(int(neighbors[start][int(rng.integers(0, len(neighbors[start])))]))
            while len(walk) < walk_length:
                cur = walk[-1]
                prev = walk[-2]
                nbrs = neighbors[cur]
                if len(nbrs) == 0:
                    break
                probs = transition_weights_fast(nbrs, prev, neighbors[prev], p, q)
                walk.append(_sample_neighbor(nbrs, probs, rng))
            walks.append(walk)
    return walks


def train_skipgram(walks: list[list[int]], dim: int, seed: int, fixed: dict | None = None) -> np.ndarray:
    cfg = dict(NODE2VEC_FIXED if fixed is None else fixed)
    sentences = [[str(node) for node in walk] for walk in walks]
    model = Word2Vec(
        sentences=sentences,
        vector_size=int(dim),
        window=int(cfg["window"]),
        min_count=int(cfg["min_count"]),
        sg=int(cfg["sg"]),
        hs=0,
        negative=int(cfg["negative"]),
        workers=int(cfg["workers"]),
        seed=int(seed),
        epochs=int(cfg["epochs"]),
    )
    n_nodes = max(int(token) for sentence in sentences for token in sentence) + 1
    emb = np.zeros((n_nodes, dim), dtype=np.float32)
    for i in range(n_nodes):
        key = str(i)
        if key in model.wv:
            emb[i] = model.wv[key]
    return emb


def edge_hadamard(emb: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return emb[edges[:, 0]] * emb[edges[:, 1]]


def fit_head(features: np.ndarray, labels: np.ndarray):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=300, random_state=0),
    ).fit(features, labels)


@dataclass
class Node2VecModel:
    seed: int
    config: dict
    embedding: np.ndarray
    head: object
    val_auc: float
    checkpoint_id: str

    def predict(self, edges: np.ndarray) -> np.ndarray:
        return self.head.decision_function(edge_hadamard(self.embedding, edges))

    def save_checkpoint(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(
                {
                    "seed": self.seed,
                    "config": self.config,
                    "embedding": self.embedding,
                    "head": self.head,
                    "val_auc": self.val_auc,
                    "checkpoint_id": self.checkpoint_id,
                },
                handle,
            )

    @classmethod
    def load_checkpoint(cls, path) -> "Node2VecModel":
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        return cls(**payload)


def fit_node2vec(split: SplitData, config: dict, walk_seed: int | None = None) -> Node2VecModel:
    cfg = dict(NODE2VEC_FIXED)
    cfg.update(config)
    seed = split.seed if walk_seed is None else int(walk_seed)
    walks = generate_walks(
        split.n_nodes,
        split.structure_edges,
        p=float(cfg["p"]),
        q=float(cfg["q"]),
        walk_length=int(cfg["walk_length"]),
        num_walks=int(cfg["num_walks"]),
        seed=seed,
    )
    embedding = train_skipgram(walks, dim=int(cfg["dim"]), seed=seed, fixed=cfg)
    train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
    val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
    head = fit_head(edge_hadamard(embedding, train_pairs), train_labels)
    val_auc = float(roc_auc_score(val_labels, head.decision_function(edge_hadamard(embedding, val_pairs))))
    checkpoint_id = (
        f"node2vec_seed{split.seed}_d{cfg['dim']}_p{cfg['p']}_q{cfg['q']}_"
        f"w{cfg['walk_length']}_n{cfg['num_walks']}"
    )
    return Node2VecModel(
        seed=split.seed,
        config=cfg,
        embedding=embedding,
        head=head,
        val_auc=val_auc,
        checkpoint_id=checkpoint_id,
    )
