"""OCN scoring under frozen validation/test contexts and reference statistics."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr

from lp_analysis.data import pair_keys
from lp_v2.ocn import OCNModel, build_cn_pair, column_normalize


def score_in_context(model: OCNModel, context_pairs: np.ndarray, target_pairs: np.ndarray) -> np.ndarray:
    scores = model.predict(context_pairs, batch_size=0)
    mapping = {int(k): float(s) for k, s in zip(pair_keys(context_pairs, model.n_nodes), scores)}
    missing = [int(k) for k in pair_keys(target_pairs, model.n_nodes) if int(k) not in mapping]
    if missing:
        raise KeyError(f"{len(missing)} target pairs are absent from the frozen OCN context")
    return np.array([mapping[int(k)] for k in pair_keys(target_pairs, model.n_nodes)], dtype=float)


def compute_context_stats(model: OCNModel, context_pairs: np.ndarray) -> dict:
    net, gcn_adj, raw, raw2 = model._build()
    cn1, cn2 = build_cn_pair(raw, raw2, np.asarray(context_pairs, dtype=np.int64))
    variant = net.predictor.variant
    cn1_sum = np.asarray(cn1.sum(axis=0)).ravel().astype(np.float64)
    if variant == "base":
        cn2_sum = np.asarray(cn2.sum(axis=0)).ravel().astype(np.float64)
        return {"cn1_sum": cn1_sum, "cn2_sum": cn2_sum, "cn1_scale": 1.0, "variant": variant}
    if variant == "orth":
        cn2_sum = np.asarray(cn2.sum(axis=0)).ravel().astype(np.float64)
        scale = float(np.max(np.abs(cn1.data))) if cn1.nnz else 1.0
        return {"cn1_sum": cn1_sum, "cn2_sum": cn2_sum, "cn1_scale": scale, "variant": variant}
    if variant == "normalized":
        cn2_sum = np.asarray(cn2.sum(axis=0)).ravel().astype(np.float64)
        return {"cn1_sum": cn1_sum, "cn2_sum": cn2_sum, "cn1_scale": 1.0, "variant": variant}
    cn1_norm = column_normalize(cn1, zero_unit_columns=True)
    inner = float(net.predictor.innerprod.item())
    scale = float(np.max(np.abs(cn1_norm.data))) if cn1_norm.nnz else 1.0
    coeff = inner / scale if scale > 0 else inner
    cn2_ortho = (cn2 - cn1_norm.multiply(coeff)).tocsr()
    cn2_ortho.eliminate_zeros()
    cn2_sum = np.asarray(cn2_ortho.sum(axis=0)).ravel().astype(np.float64)
    return {"cn1_sum": cn1_sum, "cn2_sum": cn2_sum, "cn1_scale": scale, "variant": variant}


def predict_with_frozen_stats(model: OCNModel, edges: np.ndarray, stats: dict, batch_size: int = 0) -> np.ndarray:
    net, gcn_adj, raw, raw2 = model._build()
    net.predictor.frozen_cn1_col_sum = stats["cn1_sum"]
    net.predictor.frozen_cn2_col_sum = stats["cn2_sum"]
    net.predictor.frozen_cn1_scale = stats.get("cn1_scale")
    size = max(1, len(edges)) if batch_size <= 0 else int(batch_size)
    scores = []
    import torch

    net.eval()
    with torch.no_grad():
        hidden = net.encode(gcn_adj)
        edges = np.asarray(edges, dtype=np.int64)
        for start in range(0, len(edges), size):
            batch = edges[start : start + size]
            cn1, cn2 = build_cn_pair(raw, raw2, batch)
            edge_t = torch.as_tensor(batch, dtype=torch.long, device=model.device)
            scores.append(net.predictor(hidden, cn1, cn2, edge_t).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


def two_pass_chunked_scores(model: OCNModel, context_pairs: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    stats = compute_context_stats(model, context_pairs)
    return predict_with_frozen_stats(model, context_pairs, stats, batch_size=chunk_size)


def reference_context_scores(model: OCNModel, reference_pairs: np.ndarray, target_pairs: np.ndarray) -> np.ndarray:
    stats = compute_context_stats(model, reference_pairs)
    return predict_with_frozen_stats(model, target_pairs, stats, batch_size=0)


def score_agreement(left: np.ndarray, right: np.ndarray) -> dict:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    spearman = spearmanr(left, right).correlation
    kendall = kendalltau(left, right).correlation
    return {
        "max_abs_diff": float(np.max(np.abs(left - right))) if len(left) else np.nan,
        "mean_abs_diff": float(np.mean(np.abs(left - right))) if len(left) else np.nan,
        "spearman": float(spearman) if spearman == spearman else np.nan,
        "kendall": float(kendall) if kendall == kendall else np.nan,
    }
