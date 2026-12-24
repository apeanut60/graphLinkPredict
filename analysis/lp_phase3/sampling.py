"""Degree-matched and hard-negative samplers with explicit failure tracking."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np

from lp_analysis.data import pair_key
from lp_analysis.features import StructuralFeatures

from .config import (
    DM_ABS_TOLERANCES,
    DM_MAX_ATTEMPTS_PER_POSITIVE,
    HARD_CN_TOLERANCES,
    HARD_DEG_TOLERANCES,
    HARD_MAX_ATTEMPTS_PER_POSITIVE,
    HARD_NEGATIVES_PER_POSITIVE,
)


def _canonical(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def degree_pair(degrees: np.ndarray, u: int, v: int) -> tuple[int, int]:
    du, dv = int(degrees[u]), int(degrees[v])
    return (du, dv) if du <= dv else (dv, du)


def nodes_by_degree(degrees: np.ndarray) -> dict[int, np.ndarray]:
    buckets: dict[int, list[int]] = defaultdict(list)
    for node, deg in enumerate(np.asarray(degrees, dtype=np.int64).tolist()):
        buckets[int(deg)].append(node)
    return {deg: np.asarray(nodes, dtype=np.int64) for deg, nodes in buckets.items()}


def _log_bucket(degree: int) -> int:
    return int(np.floor(np.log2(degree + 1)))


def sample_degree_matched_negatives(
    positives: np.ndarray,
    degrees: np.ndarray,
    forbidden_keys: set[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Match each positive to one non-edge with a similar unordered degree pair.

    Degree 0 is isolated from positive-degree buckets at every expansion step.
    The sampler never falls back to unconstrained random negatives.
    """
    positives = np.asarray(positives, dtype=np.int64)
    degrees = np.asarray(degrees, dtype=np.int64)
    n_nodes = int(len(degrees))
    buckets = nodes_by_degree(degrees)
    log_buckets: dict[int, np.ndarray] = defaultdict(list)
    for node, deg in enumerate(degrees.tolist()):
        log_buckets[_log_bucket(int(deg))].append(node)
    log_buckets = {k: np.asarray(v, dtype=np.int64) for k, v in log_buckets.items()}

    matched_pos = []
    matched_neg = []
    records = []
    used = set()

    def _draw_from(bucket: np.ndarray) -> int | None:
        if bucket is None or len(bucket) == 0:
            return None
        return int(bucket[int(rng.integers(0, len(bucket)))])

    def _candidate_nodes(target_deg: int, tol: int | None, isolate_required: bool, use_log: bool):
        if use_log:
            nodes = log_buckets.get(_log_bucket(target_deg), np.zeros(0, dtype=np.int64))
            if isolate_required:
                nodes = nodes[degrees[nodes] == 0]
            else:
                nodes = nodes[degrees[nodes] > 0]
            return nodes
        if tol == 0:
            nodes = buckets.get(target_deg, np.zeros(0, dtype=np.int64))
        else:
            collected = []
            for deg in range(max(0, target_deg - tol), target_deg + tol + 1):
                if deg in buckets:
                    collected.append(buckets[deg])
            nodes = np.concatenate(collected) if collected else np.zeros(0, dtype=np.int64)
        if isolate_required:
            nodes = buckets.get(0, np.zeros(0, dtype=np.int64))
        else:
            nodes = nodes[degrees[nodes] > 0] if len(nodes) else nodes
        return nodes

    for idx, (u, v) in enumerate(positives.tolist()):
        dmin, dmax = degree_pair(degrees, int(u), int(v))
        isolate_pair = dmin == 0
        found = None
        used_rule = None
        attempts = 0
        expansions = 0
        rules = [("abs", tol) for tol in DM_ABS_TOLERANCES] + [("log", None)]
        for rule_name, tol in rules:
            if found is not None:
                break
            if rule_name != "abs" or tol != 0:
                expansions += 1
            for _ in range(DM_MAX_ATTEMPTS_PER_POSITIVE):
                attempts += 1
                left_nodes = _candidate_nodes(dmin, 0 if rule_name == "log" else tol, isolate_pair, rule_name == "log")
                right_nodes = _candidate_nodes(dmax, 0 if rule_name == "log" else tol, False if dmax > 0 else True, rule_name == "log")
                a = _draw_from(left_nodes)
                b = _draw_from(right_nodes)
                if a is None or b is None or a == b:
                    continue
                x, y = _canonical(a, b)
                key = pair_key(x, y, n_nodes)
                if key in forbidden_keys or key in used:
                    continue
                cdmin, cdmax = degree_pair(degrees, x, y)
                if isolate_pair and cdmin != 0:
                    continue
                if (not isolate_pair) and cdmin == 0:
                    continue
                found = (x, y)
                used_rule = f"{rule_name}:{tol}"
                used.add(key)
                break
        rec = {
            "positive_index": idx,
            "u": int(u),
            "v": int(v),
            "dmin": dmin,
            "dmax": dmax,
            "matched": found is not None,
            "rule": used_rule,
            "attempts": attempts,
            "expansions": expansions if found is not None else len(rules) - 1,
            "neg_u": None if found is None else found[0],
            "neg_v": None if found is None else found[1],
            "neg_dmin": None if found is None else degree_pair(degrees, found[0], found[1])[0],
            "neg_dmax": None if found is None else degree_pair(degrees, found[0], found[1])[1],
        }
        if found is not None:
            rec["abs_err"] = abs(rec["neg_dmin"] - dmin) + abs(rec["neg_dmax"] - dmax)
            matched_pos.append((int(u), int(v)))
            matched_neg.append(found)
        else:
            rec["abs_err"] = None
        records.append(rec)

    pos_arr = np.asarray(matched_pos, dtype=np.int64).reshape(-1, 2)
    neg_arr = np.asarray(matched_neg, dtype=np.int64).reshape(-1, 2)
    return pos_arr, neg_arr, records


def _path_group(distance) -> str:
    if distance is None:
        return "disconnected"
    if distance <= 1:
        return "distance<=1"
    if distance == 2:
        return "distance=2"
    if distance == 3:
        return "distance=3"
    return "distance>=4"


def _build_graph(n_nodes: int, structure_edges: np.ndarray) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from((int(u), int(v)) for u, v in structure_edges)
    return graph


def sample_hard_negatives(
    positives: np.ndarray,
    degrees: np.ndarray,
    features: StructuralFeatures,
    structure_edges: np.ndarray,
    forbidden_keys: set[int],
    rng: np.random.Generator,
    mode: str,
    n_neg: int = HARD_NEGATIVES_PER_POSITIVE,
) -> tuple[list[dict], dict]:
    """Sample hard negatives for each positive. mode is 'cn' or 'path'."""
    positives = np.asarray(positives, dtype=np.int64)
    degrees = np.asarray(degrees, dtype=np.int64)
    n_nodes = int(len(degrees))
    buckets = nodes_by_degree(degrees)
    graph = _build_graph(n_nodes, structure_edges)
    pos_cn = features.common_neighbors(positives)
    queries = []
    n_success = 0
    n_full = 0
    expansions = 0

    dist_cache: dict[int, dict[int, int]] = {}

    def distance(anchor: int, other: int):
        if anchor not in dist_cache:
            dist_cache[anchor] = nx.single_source_shortest_path_length(graph, anchor)
        return dist_cache[anchor].get(other)

    for qid, ((u, v), cn_pos) in enumerate(zip(positives.tolist(), pos_cn.tolist())):
        if int(rng.integers(0, 2)) == 0:
            anchor, other = int(u), int(v)
        else:
            anchor, other = int(v), int(u)
        target_deg = int(degrees[other])
        target_cn = int(cn_pos)
        target_path = _path_group(distance(anchor, other))
        collected = []
        local_used = set()
        query_expansions = 0
        for cn_tol in HARD_CN_TOLERANCES if mode == "cn" else (0,):
            for deg_tol in HARD_DEG_TOLERANCES:
                if len(collected) >= n_neg:
                    break
                if cn_tol or deg_tol:
                    query_expansions += 1
                nodes = []
                for deg in range(max(0, target_deg - deg_tol), target_deg + deg_tol + 1):
                    if deg in buckets:
                        nodes.append(buckets[deg])
                if not nodes:
                    continue
                pool = np.concatenate(nodes)
                order = rng.permutation(len(pool))
                limit = min(len(order), HARD_MAX_ATTEMPTS_PER_POSITIVE)
                cand_w = []
                cand_pairs = []
                for idx in order[:limit]:
                    w = int(pool[int(idx)])
                    if w == anchor:
                        continue
                    x, y = _canonical(anchor, w)
                    key = pair_key(x, y, n_nodes)
                    if key in forbidden_keys or key in local_used:
                        continue
                    cand_w.append(w)
                    cand_pairs.append((x, y))
                if not cand_pairs:
                    continue
                cand_pairs_arr = np.asarray(cand_pairs, dtype=np.int64)
                cn_vals = (
                    features.common_neighbors(cand_pairs_arr)
                    if mode == "cn"
                    else np.zeros(len(cand_pairs_arr), dtype=int)
                )
                for w, (x, y), cn_neg in zip(cand_w, cand_pairs, cn_vals.tolist()):
                    if len(collected) >= n_neg:
                        break
                    if mode == "cn":
                        if target_cn == 0 and int(cn_neg) != 0:
                            continue
                        if abs(int(cn_neg) - target_cn) > cn_tol:
                            continue
                    else:
                        if _path_group(distance(anchor, w)) != target_path:
                            continue
                    key = pair_key(x, y, n_nodes)
                    local_used.add(key)
                    collected.append(
                        {
                            "neg_u": int(x),
                            "neg_v": int(y),
                            "replacement": int(w),
                            "cn_tol": cn_tol if mode == "cn" else None,
                            "deg_tol": deg_tol,
                        }
                    )
            if len(collected) >= n_neg:
                break
        expansions += query_expansions
        if collected:
            n_success += 1
        if len(collected) >= n_neg:
            n_full += 1
        queries.append(
            {
                "query_id": qid,
                "anchor": anchor,
                "positive_u": int(u),
                "positive_v": int(v),
                "positive_cn": target_cn,
                "positive_path_group": target_path,
                "other_degree": target_deg,
                "n_matched": len(collected),
                "expansions": query_expansions,
                "negatives": collected,
            }
        )
    meta = {
        "mode": mode,
        "n_positives": int(len(positives)),
        "n_queries_with_any_negative": n_success,
        "n_queries_with_full_negatives": n_full,
        "coverage_any": n_success / max(1, len(positives)),
        "coverage_full": n_full / max(1, len(positives)),
        "target_negatives_per_positive": n_neg,
        "expansion_events": expansions,
    }
    return queries, meta


def sample_reference_nonedges(n_nodes: int, n_needed: int, forbidden_keys: set[int], rng: np.random.Generator) -> np.ndarray:
    out = []
    used = set()
    while len(out) < n_needed:
        draw = np.sort(rng.integers(n_nodes, size=(max(1000, 2 * (n_needed - len(out))), 2)), axis=1)
        for u, v in draw:
            if u == v:
                continue
            key = pair_key(int(u), int(v), n_nodes)
            if key in forbidden_keys or key in used:
                continue
            used.add(key)
            out.append((int(u), int(v)))
            if len(out) >= n_needed:
                break
    return np.asarray(out, dtype=np.int64)
