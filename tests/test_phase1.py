"""Unit tests for phase-1 sampling, metrics, leakage checks, and Top-K logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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
from lp_analysis.interface import assert_candidate_alignment, historical_standard_wide  # noqa: E402
from lp_analysis.metrics import (  # noqa: E402
    assign_cn_groups,
    overlap_at_k,
    safe_auc_ap,
    topk_indices,
)
from lp_analysis.sampling import (  # noqa: E402
    SamplingError,
    known_edge_keys,
    sample_degree_corrected_negatives,
)


class Phase1Tests(unittest.TestCase):
    def test_undirected_canonicalization_and_dedup(self):
        raw = np.array([[3, 1], [1, 3], [2, 2], [0, 4], [4, 0], [5, 1]])
        out = canonical_pairs(raw)
        np.testing.assert_array_equal(out, np.array([[0, 4], [1, 3], [1, 5]]))
        self.assertTrue(np.all(out[:, 0] < out[:, 1]))

    def test_positive_negative_no_overlap_and_negatives_not_in_full_graph(self):
        n_nodes = 30
        rng = np.random.default_rng(0)
        edges = canonical_pairs(rng.integers(0, n_nodes, size=(80, 2)))
        split = split_edges(n_nodes, edges, seed=7)
        full = set(map(int, pair_keys(split.full_edges, n_nodes)))
        test_pos = set(map(int, pair_keys(split.test_pos, n_nodes)))
        test_neg = set(map(int, pair_keys(split.test_neg, n_nodes)))
        self.assertTrue(test_pos.isdisjoint(test_neg))
        self.assertTrue(test_neg.isdisjoint(full))
        self.assertTrue(test_pos.issubset(full))
        structure = set(map(int, pair_keys(split.structure_edges, n_nodes)))
        self.assertTrue(set(map(int, pair_keys(split.val_pos, n_nodes))).isdisjoint(structure))
        self.assertTrue(test_pos.isdisjoint(structure))

    def test_train_features_ignore_held_out_edges(self):
        train_edges = np.array([[0, 1], [1, 2]])
        held_out = np.array([[0, 2]])
        adjacency = adjacency_from_edges(3, train_edges)
        features = StructuralFeatures(adjacency, katz=False)
        self.assertEqual(features.common_neighbors(held_out)[0], 1)
        self.assertEqual(features.common_neighbors(np.array([[0, 1]]))[0], 0)
        leaked = adjacency_from_edges(3, np.vstack([train_edges, held_out]))
        leaked_features = StructuralFeatures(leaked, katz=False)
        self.assertEqual(leaked_features.common_neighbors(np.array([[0, 1]]))[0], 1)

    def test_degree_corrected_sampler_rules_and_reproducibility(self):
        degrees = np.array([0, 1, 2, 3, 4, 5, 1, 2])
        n_nodes = len(degrees)
        known = canonical_pairs(np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]))
        forbidden = known_edge_keys(known, n_nodes)
        a, meta_a = sample_degree_corrected_negatives(
            degrees, 8, forbidden, np.random.default_rng(123), max_attempts=50_000
        )
        b, _ = sample_degree_corrected_negatives(
            degrees, 8, forbidden, np.random.default_rng(123), max_attempts=50_000
        )
        np.testing.assert_array_equal(a, b)
        self.assertEqual(meta_a["accepted"], 8)
        self.assertTrue(np.all(a[:, 0] < a[:, 1]))
        keys = set(map(int, pair_keys(a, n_nodes)))
        self.assertEqual(len(keys), 8)
        self.assertTrue(keys.isdisjoint(forbidden))
        self.assertFalse(np.any(a == 0))
        c, _ = sample_degree_corrected_negatives(
            degrees, 8, forbidden, np.random.default_rng(124), max_attempts=50_000
        )
        self.assertFalse(np.array_equal(a, c))

    def test_degree_corrected_sampler_errors_without_relaxing_rules(self):
        degrees = np.array([1, 1, 1])
        known = canonical_pairs(np.array([[0, 1], [0, 2], [1, 2]]))
        forbidden = known_edge_keys(known, 3)
        with self.assertRaises(SamplingError):
            sample_degree_corrected_negatives(
                degrees, n_needed=1, forbidden_keys=forbidden, rng=np.random.default_rng(0), max_attempts=200
            )

    def test_single_class_group_metrics_are_na(self):
        auc, ap, n_pos, n_neg = safe_auc_ap([1, 1, 1], [0.2, 0.3, 0.4])
        self.assertTrue(np.isnan(auc) and np.isnan(ap))
        self.assertEqual((n_pos, n_neg), (3, 0))
        auc, ap, _, _ = safe_auc_ap([0, 0], [0.1, 0.9])
        self.assertTrue(np.isnan(auc) and np.isnan(ap))

    def test_cn_groups_apply_to_all_candidates(self):
        groups = assign_cn_groups([0, 1, 2, 3, 9])
        self.assertEqual(list(groups), ["CN=0", "CN=1-2", "CN=1-2", "CN>=3", "CN>=3"])

    def test_candidate_alignment_requires_same_pairs_and_finite_scores(self):
        frame = pd.DataFrame(
            {
                "source": [0, 1],
                "target": [2, 3],
                "label": [1, 0],
                "PA": [1.0, 2.0],
                "CN": [0.0, 1.0],
            }
        )
        assert_candidate_alignment(frame, models=["PA", "CN"])
        bad = frame.copy()
        bad.loc[1, "source"] = 3
        bad.loc[1, "target"] = 1
        with self.assertRaises(AssertionError):
            assert_candidate_alignment(bad, models=["PA", "CN"])

    def test_topk_ties_denominator_and_short_candidate_lists(self):
        scores = np.array([0.5, 0.9, 0.9, 0.1])
        sources = np.array([0, 2, 1, 3])
        targets = np.array([4, 5, 6, 7])
        idx, k_used = topk_indices(scores, sources, targets, k=2)
        self.assertEqual(k_used, 2)
        self.assertEqual(list(idx), [2, 1])
        idx_short, k_short = topk_indices(scores, sources, targets, k=100)
        self.assertEqual(k_short, 4)
        self.assertEqual(len(idx_short), 4)
        overlap = overlap_at_k(np.array([0, 1, 2]), np.array([1, 2, 3]), k_used=3)
        self.assertAlmostEqual(overlap, 2 / 3)

    def test_facebook_split_matches_historical_standard_candidates(self):
        data_path = ROOT / "data" / "facebook_combined.txt.gz"
        score_path = ROOT / "results" / "facebook" / "scores_seed_42.csv.gz"
        if not data_path.exists() or not score_path.exists():
            self.skipTest("Facebook data or historical scores are missing")
        n_nodes, edges, _, _ = load_facebook_edges()
        split = split_edges(n_nodes, edges, 42)
        historical = historical_standard_wide(42)
        pos = historical[historical.label == 1][["source", "target"]].to_numpy()
        neg = historical[historical.label == 0][["source", "target"]].to_numpy()
        np.testing.assert_array_equal(pos, split.test_pos)
        np.testing.assert_array_equal(neg, split.test_neg)
        features = StructuralFeatures(split.adjacency)
        pairs = historical[["source", "target"]].to_numpy()
        cn = features.common_neighbors(pairs)
        np.testing.assert_array_equal(cn, np.rint(historical.CN_count.to_numpy()).astype(int))
        pa = split.degrees[pairs[:, 0]] * split.degrees[pairs[:, 1]]
        np.testing.assert_allclose(pa, historical.PA.to_numpy())


if __name__ == "__main__":
    unittest.main()
