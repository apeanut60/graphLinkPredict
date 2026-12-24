"""Phase-2 tests for data integrity, OCN context, ablation isolation, and metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_analysis.data import canonical_pairs, pair_keys, split_edges  # noqa: E402
from lp_analysis.features import StructuralFeatures  # noqa: E402
from lp_analysis.metrics import safe_auc_ap, topk_indices  # noqa: E402
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives  # noqa: E402
from lp_phase2.data import load_facebook, load_lastfm  # noqa: E402
from lp_phase2.missingness import sample_node_centric, sample_uniform  # noqa: E402
from lp_phase2.protocol import score_ocn_union_context, unique_union_pairs  # noqa: E402
from lp_v2.node2vec import adjacency_lists, transition_weights  # noqa: E402
from lp_v2.ocn import OCNModel, OCNNet, column_normalize, fit_ocn, pairwise_overlap, undirected_csr  # noqa: E402
from lp_v2.refined_gae import RefinedGAE  # noqa: E402


def _toy_split(seed: int = 3):
    n_nodes = 24
    rng = np.random.default_rng(0)
    edges = []
    for i in range(n_nodes):
        edges.append((i, (i + 1) % n_nodes))
        edges.append((i, (i + 2) % n_nodes))
        if rng.random() < 0.4:
            edges.append((i, (i + 5) % n_nodes))
    edges = canonical_pairs(np.asarray(edges, dtype=np.int64))
    return split_edges(n_nodes, edges, seed)


class Phase2Tests(unittest.TestCase):
    def test_lastfm_and_facebook_sizes(self):
        fb = load_facebook()
        lf = load_lastfm()
        self.assertEqual((fb["n_nodes"], len(fb["edges"])), (4039, 88234))
        self.assertEqual((lf["n_nodes"], len(lf["edges"])), (7624, 27806))
        self.assertEqual(lf["stats"]["n_self_loops_removed"], 0)
        self.assertEqual(lf["stats"]["n_duplicate_or_reverse_removed"], 0)
        self.assertFalse(lf["stats"]["used_node_attributes"])
        self.assertFalse(lf["stats"]["used_node_labels"])

    def test_split_has_no_test_edges_in_structure(self):
        data = load_lastfm()
        split = split_edges(data["n_nodes"], data["edges"], 42)
        struct = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
        test = set(map(int, pair_keys(split.test_pos, split.n_nodes)))
        val = set(map(int, pair_keys(split.val_pos, split.n_nodes)))
        train = set(map(int, pair_keys(split.train_pos, split.n_nodes)))
        self.assertTrue(struct.isdisjoint(test))
        self.assertTrue(struct.isdisjoint(val))
        self.assertTrue(struct.isdisjoint(train))
        self.assertEqual(len(split.test_pos) + len(split.val_pos) + len(split.train_pos) + len(split.structure_edges), len(data["edges"]))

    def test_negatives_are_not_positives(self):
        data = load_lastfm()
        split = split_edges(data["n_nodes"], data["edges"], 66)
        known = known_edge_keys(split.full_edges, split.n_nodes)
        for pairs in (split.train_neg, split.val_neg, split.test_neg):
            keys = set(map(int, pair_keys(pairs, split.n_nodes)))
            self.assertTrue(keys.isdisjoint(known))
        dc, meta = sample_degree_corrected_negatives(
            split.degrees, len(split.test_pos), known, np.random.default_rng(10066)
        )
        self.assertEqual(len(dc), len(split.test_pos))
        self.assertGreater(meta["attempts"], 0)
        self.assertTrue(set(map(int, pair_keys(dc, split.n_nodes))).isdisjoint(known))

    def test_node2vec_transition_rule(self):
        edges = np.array([[0, 1], [1, 2], [1, 3], [0, 3]], dtype=np.int64)
        neigh = adjacency_lists(4, edges)
        sets = [set(x.tolist()) for x in neigh]
        weights = transition_weights(neigh[1], prev=0, neighbor_sets=sets, p=0.5, q=2.0)
        # neighbors of 1: 0,2,3. Return to 0 has weight 1/p=2; 3 is neighbor of 0 so weight 1; 2 is neither so 1/q=0.5
        expected = np.array([2.0, 0.5, 1.0])
        expected = expected / expected.sum()
        np.testing.assert_allclose(weights, expected)

    def test_ocn_column_normalize_is_batch_dependent(self):
        n_nodes = 12
        edges = canonical_pairs(
            np.array([(i, (i + 1) % n_nodes) for i in range(n_nodes)] + [(i, (i + 3) % n_nodes) for i in range(n_nodes)])
        )
        adj = undirected_csr(n_nodes, edges)
        candidates = canonical_pairs(np.array([(i, (i + 2) % n_nodes) for i in range(n_nodes)] + [(i, (i + 4) % n_nodes) for i in range(n_nodes)]))
        self.assertGreaterEqual(len(candidates), 12)
        a = pairwise_overlap(adj, adj, candidates[:4])
        b = pairwise_overlap(adj, adj, candidates[:12])
        na = column_normalize(a, zero_unit_columns=True)
        nb = column_normalize(b, zero_unit_columns=True)
        # The first four rows can change when later rows alter column sums.
        diff = float(np.abs(na[:4].toarray() - nb[:4].toarray()).max())
        self.assertGreater(diff, 0.0)
        self.assertEqual(na.shape[0], 4)
        self.assertEqual(nb.shape[0], 12)

    def test_ocn_union_context_pairs_standard_and_dc(self):
        split = _toy_split()
        cfg = {
            "hiddim": 16,
            "dropout": 0.0,
            "predictor_dropout": 0.0,
            "lr_gnn": 0.01,
            "lr_pred": 0.01,
            "epochs": 2,
            "patience": 2,
            "batch_size": 8,
            "ln": True,
            "lnnn": True,
            "tailact": True,
            "variant": "full",
        }
        model = fit_ocn(split, cfg)
        std = np.vstack([split.test_pos, split.test_neg])
        dc_neg, _ = sample_degree_corrected_negatives(
            split.degrees, len(split.test_pos), known_edge_keys(split.full_edges, split.n_nodes), np.random.default_rng(9)
        )
        dc = np.vstack([split.test_pos, dc_neg])
        std_scores, dc_scores, union, _ = score_ocn_union_context(model, std, dc, split.n_nodes)
        # Shared positives must receive identical scores under the union context.
        np.testing.assert_allclose(std_scores[: len(split.test_pos)], dc_scores[: len(split.test_pos)])
        self.assertEqual(len(union), len(unique_union_pairs([std, dc], split.n_nodes)))
        self.assertTrue(np.isfinite(std_scores).all())

    def test_ablation_variants_change_features_not_encoder_shape(self):
        split = _toy_split()
        hidden = 8
        nets = {}
        for variant in ("full", "orth", "normalized"):
            cfg = {"hiddim": hidden, "dropout": 0.0, "predictor_dropout": 0.0, "ln": True, "lnnn": True, "tailact": True, "variant": variant}
            nets[variant] = OCNNet(split.n_nodes, cfg)
            self.assertEqual(sum(p.numel() for p in nets[variant].parameters()), sum(p.numel() for p in nets["full"].parameters()))
        adj = undirected_csr(split.n_nodes, split.structure_edges)
        adj2 = (adj @ adj).tocsr()
        cn1 = pairwise_overlap(adj, adj, split.train_pos[:8])
        cn2 = pairwise_overlap(adj, adj2, split.train_pos[:8])
        outs = {}
        for variant, net in nets.items():
            net.eval()
            # Freeze a non-zero running inner product so orthogonalization is active.
            net.predictor.innerprod.fill_(1.5)
            a, b = net.predictor.orthogonalize(cn1, cn2)
            outs[variant] = (a.toarray(), b.toarray())
        self.assertFalse(np.allclose(outs["full"][0], outs["orth"][0]))
        self.assertFalse(np.allclose(outs["full"][1], outs["normalized"][1]))
        self.assertFalse(np.allclose(outs["orth"][1], outs["normalized"][1]))

    def test_missingness_keeps_equal_edge_budget(self):
        data = load_lastfm()
        split = split_edges(data["n_nodes"], data["edges"], 42)
        n_keep = int(round(0.75 * len(split.structure_edges)))
        uniform = sample_uniform(split.structure_edges, n_keep, np.random.default_rng(1))
        node_centric, selected, _, _ = sample_node_centric(split.structure_edges, split.n_nodes, n_keep, np.random.default_rng(2))
        self.assertEqual(len(uniform), n_keep)
        self.assertEqual(len(node_centric), n_keep)
        self.assertGreater(len(selected), 0)
        # Supervised/test positives stay outside the reduced structure graph by construction of the original split.
        kept = set(map(int, pair_keys(uniform, split.n_nodes)))
        self.assertTrue(kept.isdisjoint(set(map(int, pair_keys(split.test_pos, split.n_nodes)))))

    def test_topk_alignment_and_auc(self):
        scores = np.array([0.1, 0.9, 0.9, 0.2])
        sources = np.array([0, 1, 0, 2])
        targets = np.array([1, 3, 2, 3])
        idx, k = topk_indices(scores, sources, targets, 2)
        self.assertEqual(k, 2)
        # Tie between 0.9 scores broken by source then target: (0,2) before (1,3)
        self.assertEqual(list(idx), [2, 1])
        auc, ap, n_pos, n_neg = safe_auc_ap([1, 0, 1, 0], [0.8, 0.1, 0.7, 0.2])
        self.assertGreater(auc, 0.9)
        self.assertEqual((n_pos, n_neg), (2, 2))

    def test_refined_gae_forward_shapes(self):
        split = _toy_split()
        cfg = {"emb_dim": 8, "hidden": 8, "prop_step": 2, "mlp_layers": 2, "dropout": 0.0, "residual": 0.1, "mlp_res": True, "norm": False}
        model = RefinedGAE(split.n_nodes, cfg)
        from lp_analysis.models import adj_tensor

        z = model.encode(adj_tensor(split.adjacency, "cpu"))
        logits = model.decode(z, torch.as_tensor(split.test_pos[:5], dtype=torch.long))
        self.assertEqual(tuple(z.shape), (split.n_nodes, 8))
        self.assertEqual(tuple(logits.shape), (5,))

    def test_checkpoint_reload_matches(self):
        split = _toy_split()
        cfg = {
            "hiddim": 16,
            "dropout": 0.0,
            "predictor_dropout": 0.0,
            "lr_gnn": 0.01,
            "lr_pred": 0.01,
            "epochs": 2,
            "patience": 2,
            "batch_size": 8,
            "ln": True,
            "lnnn": True,
            "tailact": True,
            "variant": "full",
        }
        model = fit_ocn(split, cfg)
        path = ROOT / "analysis" / "phase2" / "tests" / "toy_ocn.pt"
        model.save_checkpoint(path)
        loaded = OCNModel.load_checkpoint(path, split.adjacency)
        a = model.predict(split.test_pos, batch_size=0)
        b = loaded.predict(split.test_pos, batch_size=0)
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
