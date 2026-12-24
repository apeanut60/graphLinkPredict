"""Fixed OCN evaluation context and candidate construction."""

from __future__ import annotations

import numpy as np

from lp_analysis.data import pair_keys, stack_labeled
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives

from .config import EVAL_SEED_OFFSET


def build_eval_candidates(split):
    std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
    eval_seed = EVAL_SEED_OFFSET + split.seed
    dc_neg, sample_meta = sample_degree_corrected_negatives(
        split.degrees,
        n_needed=len(split.test_pos),
        forbidden_keys=known_edge_keys(split.full_edges, split.n_nodes),
        rng=np.random.default_rng(eval_seed),
    )
    sample_meta.update({"split_seed": split.seed, "eval_seed": eval_seed})
    dc_pairs, dc_labels = stack_labeled(split.test_pos, dc_neg)
    return {
        "standard_pairs": std_pairs,
        "standard_labels": std_labels,
        "dc_pairs": dc_pairs,
        "dc_labels": dc_labels,
        "dc_neg": dc_neg,
        "sample_meta": sample_meta,
    }


def unique_union_pairs(pair_sets: list[np.ndarray], n_nodes: int) -> np.ndarray:
    union = np.vstack(pair_sets)
    keys = pair_keys(union, n_nodes)
    order = np.argsort(keys, kind="mergesort")
    union = union[order]
    keys = keys[order]
    keep = np.ones(len(union), dtype=bool)
    keep[1:] = keys[1:] != keys[:-1]
    unique = union[keep]
    # Canonical orientation, deterministic key order.
    unique = np.sort(unique, axis=1)
    order = np.argsort(pair_keys(unique, n_nodes), kind="mergesort")
    return unique[order]


def score_ocn_union_context(model, std_pairs, dc_pairs, n_nodes: int):
    """Score the unlabeled union of Standard and DC candidates in one full-set pass."""
    unique = unique_union_pairs([std_pairs, dc_pairs], n_nodes)
    scores = model.predict(unique, batch_size=0)
    mapping = {int(k): float(s) for k, s in zip(pair_keys(unique, n_nodes), scores)}
    std = np.array([mapping[int(k)] for k in pair_keys(std_pairs, n_nodes)], dtype=float)
    dc = np.array([mapping[int(k)] for k in pair_keys(dc_pairs, n_nodes)], dtype=float)
    return std, dc, unique, scores


def score_ocn_setting_full(model, pairs):
    return model.predict(pairs, batch_size=0)


def score_ocn_official_batch(model, pairs):
    return model.predict(pairs, batch_size=int(model.config["batch_size"]))
