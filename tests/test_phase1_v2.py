"""Unit tests for phase-1 v2 pairing, new models, grouping, and Top-K."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_analysis.data import (  # noqa: E402
    adjacency_from_edges,
    canonical_pairs,
    load_facebook_edges,
    pair_keys,
    split_edges,
)
from lp_analysis.features import StructuralFeatures  # noqa: E402
from lp_analysis.metrics import assign_cn_groups, overlap_at_k, safe_auc_ap, topk_indices  # noqa: E402
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives  # noqa: E402
from lp_v2.node2vec import (  # noqa: E402
    adjacency_lists,
    fit_node2vec,
    generate_walks,
    transition_weights,
    transition_weights_fast,
)
from lp_v2.ocn import OCNModel, build_cn_pair, fit_ocn, pairwise_overlap  # noqa: E402
from lp_v2.refined_gae import RefinedGAE, RefinedGAEModel, fit_refined_gae  # noqa: E402


def _toy_split(seed: int = 3):
    n_nodes = 24
    rng = np.random.default_rng(0)
    edges = canonical_pairs(rng.integers(0, n_nodes, size=(90, 2)))
    return split_edges(n_nodes, edges, seed=seed)


class Phase1V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n_nodes, cls.edges, _, _ = load_facebook_edges()

    def test_three_seed_split_integrity(self):
        for seed in (42, 66, 328):
            split = split_edges(self.n_nodes, self.edges, seed)
            self.assertEqual(len(split.structure_edges), 52940)
            self.assertEqual(len(split.test_pos), 8824)
            structure = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
            for part in (split.train_pos, split.val_pos, split.test_pos):
                keys = set(map(int, pair_keys(part, split.n_nodes)))
                self.assertTrue(keys.isdisjoint(structure))
            full = set(map(int, pair_keys(split.full_edges, split.n_nodes)))
            test_neg = set(map(int, pair_keys(split.test_neg, split.n_nodes)))
            test_pos = set(map(int, pair_keys(split.test_pos, split.n_nodes)))
            self.assertTrue(test_pos.isdisjoint(test_neg))
            self.assertTrue(test_neg.isdisjoint(full))

    def test_degree_corrected_reproducible(self):
        split = split_edges(self.n_nodes, self.edges, 42)
        forbidden = known_edge_keys(split.full_edges, split.n_nodes)
        a, _ = sample_degree_corrected_negatives(split.degrees, 32, forbidden, np.random.default_rng(10042))
        b, _ = sample_degree_corrected_negatives(split.degrees, 32, forbidden, np.random.default_rng(10042))
        np.testing.assert_array_equal(a, b)

    def test_node2vec_second_order_weights(self):
        neighbors = np.array([1, 2, 3], dtype=np.int64)
        neighbor_sets = [set(), {0, 2}, {1, 3}, {1}]
        weights = transition_weights(neighbors, prev=1, neighbor_sets=neighbor_sets, p=0.5, q=2.0)
        # dst=1 returns to prev -> 1/p=2; dst=2 is a neighbor of prev -> 1; dst=3 is neither -> 1/q=0.5
        raw = np.array([2.0, 1.0, 0.5])
        np.testing.assert_allclose(weights, raw / raw.sum())
        fast = transition_weights_fast(neighbors, prev=1, prev_neighbors=np.array([0, 2]), p=0.5, q=2.0)
        np.testing.assert_allclose(fast, weights)

    def test_node2vec_walks_stay_on_structure_graph(self):
        split = _toy_split()
        walks = generate_walks(split.n_nodes, split.structure_edges, 1.0, 1.0, 8, 2, seed=0)
        allowed = {tuple(x) for x in split.structure_edges.tolist()}
        allowed |= {(v, u) for u, v in allowed}
        for walk in walks:
            for a, b in zip(walk, walk[1:]):
                self.assertIn((a, b), allowed)

    def test_single_class_group_returns_nan(self):
        auc, ap, n_pos, n_neg = safe_auc_ap(np.ones(5), np.arange(5))
        self.assertTrue(np.isnan(auc))
        self.assertTrue(np.isnan(ap))
        self.assertEqual((n_pos, n_neg), (5, 0))

    def test_topk_tie_break_is_deterministic(self):
        scores = np.array([0.5, 0.9, 0.9, 0.1])
        sources = np.array([0, 2, 1, 3])
        targets = np.array([4, 5, 6, 7])
        idx, k_used = topk_indices(scores, sources, targets, 2)
        self.assertEqual(k_used, 2)
        np.testing.assert_array_equal(idx, np.array([2, 1]))
        self.assertAlmostEqual(overlap_at_k(idx, idx, 2), 1.0)

    def test_cn_groups_and_features_use_train_graph_only(self):
        split = _toy_split()
        features = StructuralFeatures(split.adjacency, katz=False)
        self.assertEqual(float(split.adjacency[split.test_pos[0, 0], split.test_pos[0, 1]]), 0.0)
        leaked = adjacency_from_edges(split.n_nodes, np.vstack([split.structure_edges, split.train_pos[:1]]))
        leaked_features = StructuralFeatures(leaked, katz=False)
        train_edge = split.train_pos[:1]
        self.assertGreaterEqual(
            int(leaked_features.common_neighbors(train_edge)[0]),
            int(features.common_neighbors(train_edge)[0]),
        )
        groups = assign_cn_groups(features.common_neighbors(np.vstack([split.test_pos, split.test_neg])))
        self.assertTrue(set(groups).issubset({"CN=0", "CN=1-2", "CN>=3"}))

    def test_new_models_smoke_train_save_load(self):
        split = _toy_split()
        n2v = fit_node2vec(
            split,
            {"dim": 8, "p": 1.0, "q": 1.0, "walk_length": 6, "num_walks": 2, "window": 3, "epochs": 1, "negative": 2, "workers": 1},
        )
        refined_cfg = {
            "emb_dim": 8,
            "hidden": 8,
            "prop_step": 2,
            "mlp_layers": 2,
            "dropout": 0.0,
            "residual": 0.1,
            "lr": 0.01,
            "epochs": 2,
            "patience": 2,
            "batch_size": 16,
            "mlp_res": True,
            "norm": False,
        }
        ocn_cfg = {
            "hiddim": 8,
            "mplayers": 1,
            "dropout": 0.0,
            "predictor_dropout": 0.0,
            "lr_gnn": 0.01,
            "lr_pred": 0.01,
            "epochs": 2,
            "patience": 2,
            "batch_size": 16,
            "ln": True,
            "lnnn": True,
            "tailact": True,
        }
        refined = fit_refined_gae(split, refined_cfg, device="cpu")
        ocn = fit_ocn(split, ocn_cfg, device="cpu")
        edges = np.vstack([split.test_pos, split.test_neg])
        for model in (n2v, refined, ocn):
            scores = model.predict(edges)
            self.assertEqual(scores.shape, (len(edges),))
            self.assertTrue(np.isfinite(scores).all())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            n2v.save_checkpoint(tmp / "n2v.pkl")
            refined.save_checkpoint(tmp / "r.pt")
            ocn.save_checkpoint(tmp / "o.pt")
            n2v2 = type(n2v).load_checkpoint(tmp / "n2v.pkl")
            refined2 = RefinedGAEModel.load_checkpoint(tmp / "r.pt", split.adjacency)
            ocn2 = OCNModel.load_checkpoint(tmp / "o.pt", split.adjacency)
            np.testing.assert_allclose(n2v.predict(edges), n2v2.predict(edges), atol=1e-7)
            np.testing.assert_allclose(refined.predict(edges), refined2.predict(edges), atol=1e-6)
            np.testing.assert_allclose(ocn.predict(edges), ocn2.predict(edges), atol=1e-5)

    def test_refined_forward_shape_and_backward(self):
        split = _toy_split()
        cfg = {
            "emb_dim": 8,
            "hidden": 8,
            "prop_step": 2,
            "mlp_layers": 3,
            "dropout": 0.1,
            "residual": 0.1,
            "mlp_res": True,
        }
        model = RefinedGAE(split.n_nodes, cfg)
        from lp_analysis.models import adj_tensor

        adj = adj_tensor(split.adjacency, "cpu")
        edges = torch.as_tensor(split.train_pos[:5], dtype=torch.long)
        logits = model(adj, edges)
        self.assertEqual(tuple(logits.shape), (5,))
        loss = logits.mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_ocn_cn_overlap_matches_common_neighbors(self):
        split = _toy_split()
        features = StructuralFeatures(split.adjacency, katz=False)
        edges = split.test_pos[:10]
        cn1, _ = build_cn_pair(split.adjacency, (split.adjacency @ split.adjacency).tocsr(), edges)
        counts = np.asarray(cn1.sum(axis=1)).ravel()
        np.testing.assert_allclose(counts, features.common_neighbors(edges), atol=1e-6)

    def test_held_out_edges_absent_from_ocn_adjacency(self):
        split = _toy_split()
        raw = split.adjacency
        for part in (split.train_pos, split.val_pos, split.test_pos):
            self.assertEqual(float(raw[part[:, 0], part[:, 1]].sum()), 0.0)

    def test_saved_v2_predictions_are_paired_and_aligned(self):
        pred_dir = ROOT / "analysis" / "phase1_v2" / "predictions"
        pairing_path = ROOT / "analysis" / "phase1_v2" / "tables" / "checkpoint_pairing_checks.csv"
        if not pred_dir.exists() or not pairing_path.exists():
            self.skipTest("phase1_v2 predictions have not been generated yet")
        pairing = pd.read_csv(pairing_path)
        self.assertTrue(pairing["same_checkpoint"].all())
        self.assertTrue((pairing["reload_max_abs_diff"] <= 1e-8).all())
        models = [
            "PA", "CN", "RA", "L3", "L3-norm", "Katz", "SVD-LR", "node2vec",
            "GAE-dot", "GAE-LR", "Refined-GAE-adapted", "GAE+Struct", "Struct-LR", "OCN",
        ]
        for seed in (42, 66, 328):
            for setting in ("standard", "degree_corrected"):
                path = pred_dir / f"{setting}_seed_{seed}.csv.gz"
                frame = pd.read_csv(path)
                self.assertEqual(
                    list(frame.columns),
                    ["dataset", "split_seed", "model", "setting", "source", "target", "label", "score", "checkpoint_id"],
                )
                self.assertEqual(set(frame.split_seed.unique()), {seed})
                counts = frame.groupby("model").size()
                self.assertTrue((counts == 17648).all())
                ref = frame[frame.model == "CN"][["source", "target", "label"]].to_numpy()
                for model in models:
                    part = frame[frame.model == model]
                    np.testing.assert_array_equal(part[["source", "target", "label"]].to_numpy(), ref)
                    self.assertTrue(np.isfinite(part.score.to_numpy()).all())
                    if model not in {"PA", "CN", "RA", "L3", "L3-norm", "Katz"}:
                        ids = part.checkpoint_id.unique()
                        self.assertEqual(len(ids), 1)


if __name__ == "__main__":
    unittest.main()
