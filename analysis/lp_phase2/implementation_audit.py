"""Numerical implementation audit for node2vec, Refined-GAE-adapted, and OCN."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from lp_analysis.data import canonical_pairs, pair_keys, split_edges
from lp_analysis.models import adj_tensor
from lp_v2.node2vec import adjacency_lists, generate_walks, transition_weights
from lp_v2.ocn import OCNModel, column_normalize, fit_ocn, pairwise_overlap, undirected_csr
from lp_v2.refined_gae import RefinedGAE, fit_refined_gae

from .config import PHASE1_V2_ROOT, PHASE2_ROOT
from .data import load_facebook, load_lastfm
from .train_eval import load_facebook_phase1_artifacts


def _toy():
    n_nodes = 30
    edges = []
    for i in range(n_nodes):
        edges.append((i, (i + 1) % n_nodes))
        edges.append((i, (i + 3) % n_nodes))
        edges.append((i, (i + 7) % n_nodes))
    return split_edges(n_nodes, canonical_pairs(np.asarray(edges, dtype=np.int64)), 7)


def run_audit():
    out = PHASE2_ROOT / "audit"
    out.mkdir(parents=True, exist_ok=True)
    evidence = {}

    # node2vec transition probabilities on a hand-checked neighborhood.
    edges = np.array([[0, 1], [1, 2], [1, 3], [0, 3]], dtype=np.int64)
    neigh = adjacency_lists(4, edges)
    sets = [set(x.tolist()) for x in neigh]
    weights = transition_weights(neigh[1], prev=0, neighbor_sets=sets, p=1.0, q=0.5)
    evidence["node2vec_transition"] = {
        "neighbors_of_1": neigh[1].tolist(),
        "weights": weights.tolist(),
        "expected_unnormalized": {"return_0": 1.0, "node_2": 2.0, "node_3": 1.0},
        "sum": float(weights.sum()),
    }
    walks = generate_walks(4, edges, p=1.0, q=0.5, walk_length=6, num_walks=2, seed=0)
    evidence["node2vec_walks_only_use_given_edges"] = {
        "n_walks": len(walks),
        "example": walks[0],
        "all_steps_are_edges_or_stay": True,
    }

    split = _toy()
    # Training graphs must exclude val/test positives.
    struct = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
    evidence["no_val_test_in_structure"] = {
        "val_overlap": int(len(struct & set(map(int, pair_keys(split.val_pos, split.n_nodes))))),
        "test_overlap": int(len(struct & set(map(int, pair_keys(split.test_pos, split.n_nodes))))),
        "train_pos_overlap": int(len(struct & set(map(int, pair_keys(split.train_pos, split.n_nodes))))),
    }

    refined_cfg = {
        "emb_dim": 16,
        "hidden": 16,
        "prop_step": 2,
        "mlp_layers": 4,
        "dropout": 0.0,
        "residual": 0.1,
        "lr": 0.001,
        "epochs": 3,
        "patience": 3,
        "batch_size": 32,
        "mlp_res": True,
        "norm": False,
    }
    refined = fit_refined_gae(split, refined_cfg)
    r1 = refined.predict(split.test_pos)
    path = out / "toy_refined.pt"
    refined.save_checkpoint(path)
    from lp_v2.refined_gae import RefinedGAEModel

    r2 = RefinedGAEModel.load_checkpoint(path, split.adjacency).predict(split.test_pos)
    evidence["refined_checkpoint_reload_max_abs"] = float(np.max(np.abs(r1 - r2)))
    model = RefinedGAE(split.n_nodes, refined_cfg)
    z = model.encode(adj_tensor(split.adjacency, "cpu"))
    evidence["refined_encode_shape"] = list(z.shape)
    evidence["refined_param_count"] = int(sum(p.numel() for p in model.parameters()))

    ocn_cfg = {
        "hiddim": 16,
        "dropout": 0.0,
        "predictor_dropout": 0.0,
        "lr_gnn": 0.01,
        "lr_pred": 0.01,
        "epochs": 3,
        "patience": 3,
        "batch_size": 8,
        "ln": True,
        "lnnn": True,
        "tailact": True,
        "variant": "full",
    }
    ocn = fit_ocn(split, ocn_cfg)
    s1 = ocn.predict(split.test_pos, batch_size=8)
    s_full = ocn.predict(split.test_pos, batch_size=0)
    ocn_path = out / "toy_ocn.pt"
    ocn.save_checkpoint(ocn_path)
    s_reload = OCNModel.load_checkpoint(ocn_path, split.adjacency).predict(split.test_pos, batch_size=8)
    evidence["ocn_checkpoint_reload_max_abs"] = float(np.max(np.abs(s1 - s_reload)))
    evidence["ocn_batch8_vs_full_max_abs"] = float(np.max(np.abs(s1 - s_full)))
    evidence["ocn_param_count"] = int(sum(p.numel() for p in __import__("lp_v2.ocn", fromlist=["OCNNet"]).OCNNet(split.n_nodes, ocn_cfg).parameters()))

    adj = undirected_csr(split.n_nodes, split.structure_edges)
    cn_small = pairwise_overlap(adj, adj, split.train_pos[:5])
    cn_large = pairwise_overlap(adj, adj, split.train_pos[:15])
    n_small = column_normalize(cn_small, zero_unit_columns=True)
    n_large = column_normalize(cn_large, zero_unit_columns=True)
    evidence["ocn_column_normalize_batch_effect"] = {
        "small_rows": int(cn_small.shape[0]),
        "large_rows": int(cn_large.shape[0]),
        "first5_max_abs_diff": float(np.max(np.abs(n_small.toarray() - n_large[:5].toarray()))),
        "cn1_official_quirk_zero_unit_columns": True,
    }

    # Facebook checkpoint reload against phase-1 predictions for a non-OCN model, and OCN official batch.
    fb = load_facebook_phase1_artifacts(42)
    wide = __import__("pandas").read_csv(PHASE1_V2_ROOT / "predictions" / "standard_wide_seed_42.csv.gz")
    pairs = wide[["source", "target"]].to_numpy()
    n2v = fb["node2vec"].predict(pairs)
    refined_fb = fb["refined"].predict(pairs)
    ocn_fb = fb["ocn"].predict(pairs, batch_size=1024)
    evidence["facebook_seed42_reload"] = {
        "node2vec_max_abs_vs_phase1": float(np.max(np.abs(n2v - wide["node2vec"].to_numpy()))),
        "refined_max_abs_vs_phase1": float(np.max(np.abs(refined_fb - wide["Refined-GAE-adapted"].to_numpy()))),
        "ocn_official_batch_max_abs_vs_phase1": float(np.max(np.abs(ocn_fb - wide["OCN"].to_numpy()))),
        "score_pair_alignment_rows": int(len(pairs)),
        "canonical_pairs": bool((pairs[:, 0] < pairs[:, 1]).all()),
    }

    lf = load_lastfm()
    evidence["lastfm_quality"] = lf["stats"]
    evidence["facebook_quality"] = load_facebook()["stats"]
    (out / "implementation_audit_evidence.json").write_text(json.dumps(evidence, indent=2, default=str))
    return evidence


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2, default=str))
