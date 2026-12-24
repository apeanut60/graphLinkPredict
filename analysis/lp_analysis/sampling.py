"""Degree-corrected negative sampling with explicit failure on exhaustion."""

from __future__ import annotations

import numpy as np

from .config import DEGREE_CORRECTED_MAX_ATTEMPT_FACTOR, DEGREE_CORRECTED_MIN_ATTEMPTS
from .data import pair_key, pair_keys


class SamplingError(RuntimeError):
    """Raised when the requested number of negatives cannot be collected."""


def sample_degree_corrected_negatives(
    degrees: np.ndarray,
    n_needed: int,
    forbidden_keys: set[int],
    rng: np.random.Generator,
    max_attempts: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Sample undirected non-edges with endpoints drawn proportional to train degree.

    P(u) = d_train(u) / sum_v d_train(v). Isolated nodes have probability 0.
    Self-loops, known edges, and duplicate negatives are rejected. The sampler
    never silently relaxes these rules.
    """
    degrees = np.asarray(degrees, dtype=np.int64)
    n_nodes = int(len(degrees))
    if n_needed < 0:
        raise ValueError("n_needed must be non-negative")
    if n_needed == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return empty, {"attempts": 0, "accepted": 0, "rejected": 0, "max_attempts": 0}

    stubs = np.repeat(np.arange(n_nodes, dtype=np.int64), degrees)
    if len(stubs) == 0:
        raise SamplingError("Train graph has total degree 0; degree-weighted sampling is undefined.")

    if max_attempts is None:
        max_attempts = max(DEGREE_CORRECTED_MIN_ATTEMPTS, DEGREE_CORRECTED_MAX_ATTEMPT_FACTOR * n_needed)

    accepted: list[tuple[int, int]] = []
    seen: set[int] = set()
    attempts = 0
    rejected = 0
    batch_size = max(1000, 2 * n_needed)

    while len(accepted) < n_needed:
        remaining_budget = max_attempts - attempts
        if remaining_budget <= 0:
            raise SamplingError(
                "Degree-corrected sampler exhausted the attempt budget: "
                f"needed={n_needed}, collected={len(accepted)}, attempts={attempts}, "
                f"rejected={rejected}, max_attempts={max_attempts}. "
                "Sampling rules were not relaxed."
            )
        draw = min(batch_size, remaining_budget)
        left = rng.choice(stubs, size=draw, replace=True)
        right = rng.choice(stubs, size=draw, replace=True)
        attempts += draw
        for u, v in zip(left.tolist(), right.tolist()):
            if u == v:
                rejected += 1
                continue
            a, b = (u, v) if u < v else (v, u)
            key = pair_key(a, b, n_nodes)
            if key in forbidden_keys or key in seen:
                rejected += 1
                continue
            seen.add(key)
            accepted.append((a, b))
            if len(accepted) == n_needed:
                break

    pairs = np.asarray(accepted, dtype=np.int64)
    meta = {
        "attempts": int(attempts),
        "accepted": int(len(accepted)),
        "rejected": int(rejected),
        "max_attempts": int(max_attempts),
        "n_stubs": int(len(stubs)),
        "n_positive_degree_nodes": int((degrees > 0).sum()),
    }
    return pairs, meta


def known_edge_keys(full_edges: np.ndarray, n_nodes: int) -> set[int]:
    return set(map(int, pair_keys(full_edges, n_nodes)))
