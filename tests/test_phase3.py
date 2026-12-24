"""Phase-3 tests for DM/Hard sampling, OCN contexts, ablation switches, and AUC decomposition."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_analysis.data import canonical_pairs, pair_keys, split_edges  # noqa: E402
from lp_analysis.features import StructuralFeatures  # noqa: E402
from lp_analysis.sampling import known_edge_keys  # noqa: E402
from lp_phase2.data import load_facebook, load_lastfm  # noqa: E402
from lp_phase3.candidates import load_frozen  # noqa: E402
from lp_phase3.config import PHASE3_ROOT  # noqa: E402
from lp_phase3.decompose import decompose_auc  # noqa: E402
from lp_phase3.fusion import _fit_lr  # noqa: E402
from lp_phase3.load import load_split_bundle, phase3_seed_dir  # noqa: E402
from lp_phase3.metrics_local import average_rank_of_positive, pairwise_accuracy  # noqa: E402
from lp_phase3.ocn_context import compute_context_stats, predict_with_frozen_stats, score_in_context, two_pass_chunked_scores  # noqa: E402
from lp_phase3.sampling import sample_degree_matched_negatives, sample_hard_negatives  # noqa: E402
from lp_v2.ocn import OCNModel, OCNNet, fit_ocn, undirected_csr  # noqa: E402
import pandas as pd  # noqa: E402


def _toy_split(seed: int = 3):
    n_nodes = 30
    edges = []
    for i in range(n_nodes):
        edges.append((i, (i + 1) % n_nodes))
        edges.append((i, (i + 3) % n_nodes))
    edges.append((0, 10))
    edges = canonical_pairs(np.asarray(edges, dtype=np.int64))
    return split_edges(n_nodes, edges, seed)


class Phase3Tests(unittest.TestCase):
    def test_existing_dataset_sizes_unchanged(self):
        fb = load_facebook()
        lf = load_lastfm()
        self.assertEqual((fb["n_nodes"], len(fb["edges"])), (4039, 88234))
        self.assertEqual((lf["n_nodes"], len(lf["edges"])), (7624, 27806))

    def test_split_exclusivity(self):
        data = load_lastfm()
        split = split_edges(data["n_nodes"], data["edges"], 42)
        struct = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
        test = set(map(int, pair_keys(split.test_pos, split.n_nodes)))
        self.assertTrue(struct.isdisjoint(test))

    def test_dm_zero_degree_bucket_and_legality(self):
        split = _toy_split()
        # Force two isolates by using a custom degree vector on the toy graph.
        degrees = split.degrees.copy()
        degrees[0] = 0
        degrees[1] = 0
        positives = np.array([[0, 2], [3, 4], [5, 6]], dtype=np.int64)
        known = known_edge_keys(split.full_edges, split.n_nodes)
        pos, neg, records = sample_degree_matched_negatives(
            positives, degrees, known, np.random.default_rng(7)
        )
        self.assertGreaterEqual(len(records), 3)
        if len(neg):
            keys = pair_keys(neg, split.n_nodes)
            self.assertEqual(len(keys), len(set(map(int, keys))))
            self.assertTrue(set(map(int, keys)).isdisjoint(known))
            self.assertTrue(np.all(neg[:, 0] != neg[:, 1]))
        matched = [r for r in records if r["matched"]]
        for rec in matched:
            if rec["dmin"] == 0:
                self.assertEqual(rec["neg_dmin"], 0)
            else:
                self.assertGreater(rec["neg_dmin"], 0)
        failed = [r for r in records if not r["matched"]]
        for rec in failed:
            self.assertIsNone(rec["neg_u"])
            self.assertGreaterEqual(rec["expansions"], 0)

    def test_hard_negatives_are_legal(self):
        split = _toy_split()
        features = StructuralFeatures(split.adjacency)
        known = known_edge_keys(split.full_edges, split.n_nodes)
        queries, meta = sample_hard_negatives(
            split.test_pos[:5],
            split.degrees,
            features,
            split.structure_edges,
            known,
            np.random.default_rng(11),
            mode="cn",
            n_neg=3,
        )
        self.assertEqual(meta["n_positives"], 5)
        for query in queries:
            for neg in query["negatives"]:
                key = int(pair_keys(np.array([[neg["neg_u"], neg["neg_v"]]]), split.n_nodes)[0])
                self.assertNotIn(key, known)
                self.assertNotEqual(neg["neg_u"], neg["neg_v"])

    def test_local_rank_ties_do_not_use_node_ids(self):
        rank = average_rank_of_positive(0.5, np.array([0.5, 0.1]))
        self.assertAlmostEqual(rank, 1.5)
        acc = pairwise_accuracy(0.5, np.array([0.5, 0.1]))
        self.assertAlmostEqual(acc, 0.75)

    def test_auc_decomposition_reconstructs_direct_auc(self):
        rng = np.random.default_rng(0)
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        scores = rng.normal(size=len(labels))
        groups = np.array(["CN=0", "CN=0", "CN=1-2", "CN>=3", "CN=0", "CN=0", "CN=1-2", "CN=1-2", "CN>=3", "CN>=3"])
        result = decompose_auc(labels, scores, groups)
        self.assertAlmostEqual(result["weight_sum"], 1.0, places=8)
        self.assertLess(result["abs_error"], 1e-8)

    def test_ocn_base_variant_and_factorial_switches(self):
        split = _toy_split()
        raw = undirected_csr(split.n_nodes, split.structure_edges)
        raw2 = (raw @ raw).tocsr()
        edges = split.test_pos[:4]
        from lp_v2.ocn import build_cn_pair

        cn1, cn2 = build_cn_pair(raw, raw2, edges)
        base = OCNNet(split.n_nodes, {"hiddim": 8, "dropout": 0.0, "predictor_dropout": 0.0, "variant": "base"})
        orth = OCNNet(split.n_nodes, {"hiddim": 8, "dropout": 0.0, "predictor_dropout": 0.0, "variant": "orth"})
        normed = OCNNet(split.n_nodes, {"hiddim": 8, "dropout": 0.0, "predictor_dropout": 0.0, "variant": "normalized"})
        full = OCNNet(split.n_nodes, {"hiddim": 8, "dropout": 0.0, "predictor_dropout": 0.0, "variant": "full"})
        b1, b2 = base.predictor.orthogonalize(cn1, cn2)
        o1, o2 = orth.predictor.orthogonalize(cn1, cn2)
        n1, n2 = normed.predictor.orthogonalize(cn1, cn2)
        f1, f2 = full.predictor.orthogonalize(cn1, cn2)
        self.assertTrue(np.allclose(b1.toarray(), cn1.toarray()))
        self.assertTrue(np.allclose(b2.toarray(), cn2.toarray()))
        self.assertTrue(np.allclose(o1.toarray(), cn1.toarray()))
        n1_sum = np.asarray(n1.sum(axis=0)).ravel()
        raw_sum = np.asarray(cn1.sum(axis=0)).ravel()
        # normalizedCN must change at least the column-sum profile whenever raw columns are not already unit-normalized.
        if np.any(raw_sum > 1.0 + 1e-8):
            self.assertFalse(np.allclose(n1_sum, raw_sum))
        f1_sum = np.asarray(f1.sum(axis=0)).ravel()
        if np.any(raw_sum > 1.0 + 1e-8):
            self.assertFalse(np.allclose(f1_sum, raw_sum))

    def test_two_pass_chunked_scoring_matches_full_context(self):
        split = _toy_split()
        config = {
            "hiddim": 8,
            "mplayers": 1,
            "dropout": 0.0,
            "predictor_dropout": 0.0,
            "lr_gnn": 0.01,
            "lr_pred": 0.01,
            "epochs": 1,
            "patience": 1,
            "batch_size": 8,
            "ln": True,
            "lnnn": True,
            "tailact": True,
            "variant": "full",
        }
        model = fit_ocn(split, config, device="cpu")
        context = np.vstack([split.test_pos, split.test_neg])
        full = model.predict(context, batch_size=0)
        chunked = two_pass_chunked_scores(model, context, chunk_size=5)
        self.assertTrue(np.allclose(full, chunked, atol=1e-5))

    def test_frozen_lastfm_dm_includes_isolates_and_val_test_separation(self):
        frozen = load_frozen("LastFM", 42)
        payload = frozen["payload"]
        degrees = payload["degrees"]
        dm_neg = payload["dm_neg"]
        isolate_neg = ((degrees[dm_neg[:, 0]] == 0) | (degrees[dm_neg[:, 1]] == 0)).mean()
        self.assertGreater(isolate_neg, 0.05)
        val_keys = set(map(int, pair_keys(payload["val_union"], 7624)))
        test_keys = set(map(int, pair_keys(payload["test_union"], 7624)))
        # Validation and test unions may share some unlabeled non-edges by chance,
        # but validation positives must not appear in the test positive set.
        val_pos = set(map(int, pair_keys(payload["val_pos"], 7624)))
        test_pos = set(map(int, pair_keys(payload["test_pos"], 7624)))
        self.assertTrue(val_pos.isdisjoint(test_pos))
        self.assertGreater(len(val_keys), 0)
        self.assertGreater(len(test_keys), 0)

    def test_validation_and_test_contexts_are_distinct_objects(self):
        split = _toy_split()
        val_keys = set(map(int, pair_keys(np.vstack([split.val_pos, split.val_neg]), split.n_nodes)))
        test_keys = set(map(int, pair_keys(np.vstack([split.test_pos, split.test_neg]), split.n_nodes)))
        self.assertTrue(val_keys.isdisjoint(test_keys))
        self.assertTrue(set(map(int, pair_keys(split.val_pos, split.n_nodes))).isdisjoint(test_keys))

    def test_frozen_negatives_are_legal_and_unique(self):
        frozen = load_frozen("Facebook", 42)
        _, split, _ = load_split_bundle("Facebook", 42)
        known = known_edge_keys(split.full_edges, split.n_nodes)
        for name in ("dc_neg", "dm_neg", "hard_cn_neg_unique", "hard_path_neg_unique"):
            pairs = frozen["payload"][name]
            keys = pair_keys(pairs, split.n_nodes)
            self.assertEqual(len(keys), len(set(map(int, keys))))
            self.assertTrue(set(map(int, keys)).isdisjoint(known))
            self.assertTrue(np.all(pairs[:, 0] != pairs[:, 1]))
            self.assertTrue(np.all(pairs[:, 0] < pairs[:, 1]))

    def test_dm_match_records_track_failures_and_expansions(self):
        frozen = load_frozen("LastFM", 42)
        records = frozen["dm_records"]
        self.assertIn("matched", records.columns)
        self.assertIn("expansions", records.columns)
        self.assertTrue((records["matched"].astype(bool)).all())
        self.assertTrue((records["expansions"] >= 0).all())

    def test_prediction_files_are_aligned_and_finite(self):
        path = PHASE3_ROOT / "predictions" / "Facebook" / "seed_42" / "standard_context_b.csv.gz"
        self.assertTrue(path.exists())
        frame = pd.read_csv(path)
        required = ["dataset", "split_seed", "evaluation_setting", "source", "target", "label", "checkpoint_id", "context_id", "candidate_set_id"]
        for col in required:
            self.assertIn(col, frame.columns)
        for model in ("PA", "CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"):
            self.assertIn(model, frame.columns)
            self.assertTrue(np.isfinite(frame[model].to_numpy()).all())
        self.assertEqual(len(frame), frame[["source", "target"]].drop_duplicates().shape[0])

    def test_ocn_checkpoint_reload_and_fixed_context_are_consistent(self):
        _, split, _ = load_split_bundle("Facebook", 42)
        path = phase3_seed_dir("Facebook", 42) / "ocn.pt"
        self.assertTrue(path.exists())
        first = OCNModel.load_checkpoint(path, split.adjacency)
        second = OCNModel.load_checkpoint(path, split.adjacency)
        frozen = load_frozen("Facebook", 42)
        context = frozen["payload"]["test_union"]
        target = np.vstack([split.test_pos[:32], split.test_neg[:32]])
        scores_a = score_in_context(first, context, target)
        scores_b = score_in_context(second, context, target)
        self.assertTrue(np.allclose(scores_a, scores_b, atol=0.0))
        # The same pair scored twice inside one frozen context must be identical.
        scores_repeat = score_in_context(first, context, target)
        self.assertTrue(np.allclose(scores_a, scores_repeat, atol=0.0))

    def test_feature_scaler_is_fit_on_training_candidates_only(self):
        rng = np.random.default_rng(0)
        x_train = rng.normal(size=(40, 3))
        y_train = np.array([0, 1] * 20)
        x_val = rng.normal(loc=3.0, size=(20, 3))
        y_val = np.array([0, 1] * 10)
        scaler, _, _, _ = _fit_lr(x_train, y_train, x_val, y_val)
        self.assertTrue(np.allclose(scaler.mean_, x_train.mean(axis=0)))
        self.assertFalse(np.allclose(scaler.mean_, np.vstack([x_train, x_val]).mean(axis=0)))

    def test_figures_trace_to_result_files_when_present(self):
        fig = PHASE3_ROOT / "figures" / "negative_sampling_comparison.png"
        src = PHASE3_ROOT / "tables" / "all_final_protocol_metrics.csv"
        if fig.exists():
            self.assertTrue(src.exists() or (PHASE3_ROOT / "tables" / "final_protocol_metrics_original_seeds.csv").exists())
            self.assertGreater(fig.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
