"""P0 OCN inference sensitivity tests on frozen Facebook checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from lp_analysis.data import load_facebook_edges, pair_keys, split_edges, stack_labeled
from lp_analysis.features import StructuralFeatures
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives
from lp_v2.ocn import OCNModel, undirected_csr

from .config import (
    DATA_FACEBOOK,
    DEFAULT_SEEDS,
    EVAL_SEED_OFFSET,
    PHASE1_V2_ROOT,
    PHASE2_ROOT,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
)


def _metrics(labels, scores):
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "nan": int(np.isnan(scores).sum()),
        "inf": int(np.isinf(scores).sum()),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
    }


def _rank_compare(base, other, ks=(100, 500, 1000)):
    abs_diff = np.abs(base - other)
    spearman = float(spearmanr(base, other).correlation)
    kendall = float(kendalltau(base, other).correlation)
    row = {
        "max_abs": float(abs_diff.max()),
        "mean_abs": float(abs_diff.mean()),
        "spearman": spearman,
        "kendall": kendall,
    }
    for k in ks:
        base_top = set(np.argsort(-base, kind="mergesort")[:k].tolist())
        other_top = set(np.argsort(-other, kind="mergesort")[:k].tolist())
        row[f"overlap_top{k}"] = len(base_top & other_top) / k
    return row


def _load_model(seed, n_nodes, structure_edges):
    adj = undirected_csr(n_nodes, structure_edges)
    path = PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}" / "ocn.pt"
    return OCNModel.load_checkpoint(path, adj, device="cpu")


def _sample_extra_negatives(n_nodes, n_needed, forbidden, rng):
    out = []
    used = set(forbidden)
    while len(out) < n_needed:
        draw = np.sort(rng.integers(n_nodes, size=(max(1000, 2 * (n_needed - len(out))), 2)), axis=1)
        for u, v in draw:
            if u == v:
                continue
            key = int(u) * n_nodes + int(v)
            if key in used:
                continue
            used.add(key)
            out.append((int(u), int(v)))
            if len(out) >= n_needed:
                break
    return np.asarray(out, dtype=np.int64)


def run_sensitivity(seeds=DEFAULT_SEEDS):
    out_dir = PHASE2_ROOT / "audit"
    fig_dir = PHASE2_ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    n_nodes, edges, _, digest = load_facebook_edges(DATA_FACEBOOK)
    rows = []
    pair_rows = []

    for seed in seeds:
        split = split_edges(n_nodes, edges, seed)
        model = _load_model(seed, n_nodes, split.structure_edges)
        std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
        rng_dc = np.random.default_rng(EVAL_SEED_OFFSET + seed)
        dc_neg, _ = sample_degree_corrected_negatives(
            split.degrees, len(split.test_pos), known_edge_keys(split.full_edges, n_nodes), rng_dc
        )
        dc_pairs, dc_labels = stack_labeled(split.test_pos, dc_neg)

        original = model.predict(std_pairs, batch_size=1024)
        original_metrics = _metrics(std_labels, original)
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "A_original",
                "batch_size": 1024,
                "n_candidates": len(std_pairs),
                "order": "pos_then_neg",
                **original_metrics,
                "max_abs": 0.0,
                "mean_abs": 0.0,
                "spearman": 1.0,
                "kendall": 1.0,
                "overlap_top100": 1.0,
                "overlap_top500": 1.0,
                "overlap_top1000": 1.0,
            }
        )

        # Repeat original inference to measure floating-point / nondeterminism.
        repeat = model.predict(std_pairs, batch_size=1024)
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "A_repeat_float",
                "batch_size": 1024,
                "n_candidates": len(std_pairs),
                "order": "pos_then_neg",
                **_metrics(std_labels, repeat),
                **_rank_compare(original, repeat),
            }
        )

        # Test B: shuffle candidate order, restore by pair id.
        rng = np.random.default_rng(seed + 17)
        perm = rng.permutation(len(std_pairs))
        shuffled_scores = model.predict(std_pairs[perm], batch_size=1024)
        restored = np.empty_like(shuffled_scores)
        restored[perm] = shuffled_scores
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "B_shuffle_order",
                "batch_size": 1024,
                "n_candidates": len(std_pairs),
                "order": "random_permutation_restored",
                **_metrics(std_labels, restored),
                **_rank_compare(original, restored),
            }
        )

        # Test C: batch sizes including full-set scoring.
        for batch in (256, 1024, 4096, 0):
            scores = model.predict(std_pairs, batch_size=batch)
            label = "C_full_set" if batch == 0 else f"C_batch_{batch}"
            rows.append(
                {
                    "dataset": "Facebook",
                    "seed": seed,
                    "setting": SETTING_STANDARD,
                    "test": label,
                    "batch_size": len(std_pairs) if batch == 0 else batch,
                    "n_candidates": len(std_pairs),
                    "order": "pos_then_neg",
                    **_metrics(std_labels, scores),
                    **_rank_compare(original, scores),
                }
            )

        # Test D: keep a mixed labeled target subset, then insert extra unlabeled
        # non-edges in front so the original targets share batches with new pairs.
        n_target = 2000
        target_idx = np.concatenate(
            [np.arange(0, n_target // 2), np.arange(len(split.test_pos), len(split.test_pos) + n_target // 2)]
        )
        target = std_pairs[target_idx]
        target_labels = std_labels[target_idx]
        target_alone = model.predict(target, batch_size=1024)
        extra = _sample_extra_negatives(
            n_nodes,
            4000,
            set(map(int, pair_keys(edges, n_nodes))) | set(map(int, pair_keys(std_pairs, n_nodes))),
            np.random.default_rng(seed + 99),
        )
        expanded = np.vstack([extra, target])
        expanded_scores = model.predict(expanded, batch_size=1024)[len(extra) :]
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "D_expand_candidate_set",
                "batch_size": 1024,
                "n_candidates": len(expanded),
                "order": "extra_nonedges_then_fixed_mixed_targets",
                **_metrics(target_labels, expanded_scores),
                **_rank_compare(target_alone, expanded_scores),
                "target_n": n_target,
                "alone_auc": float(roc_auc_score(target_labels, target_alone)),
            }
        )

        # Test E: same target pair inside two differently composed batches.
        target_pair = split.test_pos[0]
        batch_a = np.vstack([target_pair.reshape(1, 2), std_pairs[1:1024]])
        batch_b = np.vstack([target_pair.reshape(1, 2), extra[:1023]])
        score_a = float(model.predict(batch_a, batch_size=1024)[0])
        score_b = float(model.predict(batch_b, batch_size=1024)[0])
        score_full = float(model.predict(std_pairs, batch_size=0)[0])
        pair_rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "u": int(target_pair[0]),
                "v": int(target_pair[1]),
                "score_batch_standard": score_a,
                "score_batch_extra": score_b,
                "score_full_standard": score_full,
                "abs_batch_a_vs_b": abs(score_a - score_b),
                "abs_batch_a_vs_full": abs(score_a - score_full),
            }
        )
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "E_same_pair_different_batches",
                "batch_size": 1024,
                "n_candidates": 1024,
                "order": "target_pair_first",
                "auc": np.nan,
                "ap": np.nan,
                "nan": int(np.isnan([score_a, score_b]).sum()),
                "inf": int(np.isinf([score_a, score_b]).sum()),
                "score_min": min(score_a, score_b),
                "score_max": max(score_a, score_b),
                "max_abs": abs(score_a - score_b),
                "mean_abs": abs(score_a - score_b),
                "spearman": np.nan,
                "kendall": np.nan,
                "overlap_top100": np.nan,
                "overlap_top500": np.nan,
                "overlap_top1000": np.nan,
            }
        )

        # Degree-corrected original vs full-set, and union-context protocol.
        dc_original = model.predict(dc_pairs, batch_size=1024)
        dc_full = model.predict(dc_pairs, batch_size=0)
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_DEGREE_CORRECTED,
                "test": "A_original",
                "batch_size": 1024,
                "n_candidates": len(dc_pairs),
                "order": "pos_then_neg",
                **_metrics(dc_labels, dc_original),
                "max_abs": 0.0,
                "mean_abs": 0.0,
                "spearman": 1.0,
                "kendall": 1.0,
                "overlap_top100": 1.0,
                "overlap_top500": 1.0,
                "overlap_top1000": 1.0,
            }
        )
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_DEGREE_CORRECTED,
                "test": "C_full_set",
                "batch_size": len(dc_pairs),
                "n_candidates": len(dc_pairs),
                "order": "pos_then_neg",
                **_metrics(dc_labels, dc_full),
                **_rank_compare(dc_original, dc_full),
            }
        )

        # Union context: score unique unlabeled pairs once, then extract subsets.
        union = np.vstack([std_pairs, dc_pairs])
        keys = pair_keys(union, n_nodes)
        _, first = np.unique(keys, return_index=True)
        union_unique = union[np.sort(first)]
        union_scores = model.predict(union_unique, batch_size=0)
        score_map = {int(k): float(s) for k, s in zip(pair_keys(union_unique, n_nodes), union_scores)}
        std_union = np.array([score_map[int(k)] for k in pair_keys(std_pairs, n_nodes)])
        dc_union = np.array([score_map[int(k)] for k in pair_keys(dc_pairs, n_nodes)])
        std_full = model.predict(std_pairs, batch_size=0)
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_STANDARD,
                "test": "union_context_full",
                "batch_size": len(union_unique),
                "n_candidates": len(union_unique),
                "order": "canonical_unique_union",
                **_metrics(std_labels, std_union),
                **_rank_compare(std_full, std_union),
            }
        )
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": SETTING_DEGREE_CORRECTED,
                "test": "union_context_full",
                "batch_size": len(union_unique),
                "n_candidates": len(union_unique),
                "order": "canonical_unique_union",
                **_metrics(dc_labels, dc_union),
                **_rank_compare(dc_full, dc_union),
            }
        )

        # Same positive edges under Standard vs DC original batching.
        pos_std = original[: len(split.test_pos)]
        pos_dc = dc_original[: len(split.test_pos)]
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": "standard_vs_dc_positives",
                "test": "positive_score_shift_original_batch",
                "batch_size": 1024,
                "n_candidates": len(split.test_pos),
                "order": "positives_first",
                "auc": np.nan,
                "ap": np.nan,
                "nan": 0,
                "inf": 0,
                "score_min": float(pos_std.min()),
                "score_max": float(pos_std.max()),
                **_rank_compare(pos_std, pos_dc),
            }
        )
        pos_std_u = std_union[: len(split.test_pos)]
        pos_dc_u = dc_union[: len(split.test_pos)]
        rows.append(
            {
                "dataset": "Facebook",
                "seed": seed,
                "setting": "standard_vs_dc_positives",
                "test": "positive_score_shift_union_context",
                "batch_size": len(union_unique),
                "n_candidates": len(split.test_pos),
                "order": "positives_first",
                "auc": np.nan,
                "ap": np.nan,
                "nan": 0,
                "inf": 0,
                "score_min": float(pos_std_u.min()),
                "score_max": float(pos_std_u.max()),
                **_rank_compare(pos_std_u, pos_dc_u),
            }
        )

        # Persist per-seed score tables for audit.
        pred_dir = PHASE2_ROOT / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "u": std_pairs[:, 0],
                "v": std_pairs[:, 1],
                "label": std_labels,
                "ocn_original_b1024": original,
                "ocn_full_set": std_full,
                "ocn_union_context": std_union,
                "ocn_shuffle_restored": restored,
            }
        ).to_csv(pred_dir / f"ocn_sensitivity_standard_seed_{seed}.csv.gz", index=False, compression="gzip")

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ocn_batch_sensitivity.csv", index=False)
    table.to_csv(PHASE2_ROOT / "tables" / "ocn_batch_sensitivity.csv", index=False)
    pair_table = pd.DataFrame(pair_rows)
    pair_table.to_csv(out_dir / "ocn_same_pair_batches.csv", index=False)

    _plot_sensitivity(table, fig_dir / "ocn_batch_sensitivity.png")
    summary = {
        "facebook_sha256": digest,
        "n_rows": int(len(table)),
        "max_repeat_abs": float(table.loc[table.test == "A_repeat_float", "max_abs"].max()),
        "max_shuffle_abs": float(table.loc[table.test == "B_shuffle_order", "max_abs"].max()),
        "max_full_vs_original_abs": float(table.loc[table.test == "C_full_set", "max_abs"].max()),
        "min_full_spearman": float(table.loc[table.test == "C_full_set", "spearman"].min()),
        "max_expand_abs": float(table.loc[table.test == "D_expand_candidate_set", "max_abs"].max()),
        "max_same_pair_batch_abs": float(pair_table["abs_batch_a_vs_b"].max()),
        "union_positive_max_abs": float(
            table.loc[table.test == "positive_score_shift_union_context", "max_abs"].max()
        ),
        "original_positive_max_abs": float(
            table.loc[table.test == "positive_score_shift_original_batch", "max_abs"].max()
        ),
    }
    (out_dir / "ocn_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    return table, pair_table, summary


def _plot_sensitivity(table: pd.DataFrame, path: Path):
    focus = table[table.test.isin(["B_shuffle_order", "C_batch_256", "C_batch_4096", "C_full_set", "D_expand_candidate_set"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    tests = ["B_shuffle_order", "C_batch_256", "C_batch_4096", "C_full_set", "D_expand_candidate_set"]
    labels = ["Shuffle", "Batch 256", "Batch 4096", "Full set", "Expand set"]
    x = np.arange(len(tests))
    width = 0.24
    for i, seed in enumerate(DEFAULT_SEEDS):
        sub = focus[(focus.seed == seed) & (focus.setting == SETTING_STANDARD)]
        vals = [float(sub.loc[sub.test == t, "max_abs"].iloc[0]) for t in tests]
        axes[0].bar(x + (i - 1) * width, vals, width=width, label=f"seed {seed}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Max |Δ score| vs original batch 1024")
    axes[0].set_title("Facebook OCN score change")
    axes[0].legend(frameon=False)

    auc_tests = ["A_original", "B_shuffle_order", "C_batch_256", "C_batch_4096", "C_full_set"]
    auc_labels = ["Original", "Shuffle", "Batch 256", "Batch 4096", "Full set"]
    for seed in DEFAULT_SEEDS:
        sub = table[(table.seed == seed) & (table.setting == SETTING_STANDARD) & (table.test.isin(auc_tests))]
        vals = [float(sub.loc[sub.test == t, "auc"].iloc[0]) for t in auc_tests]
        axes[1].plot(auc_labels, vals, marker="o", label=f"seed {seed}")
    axes[1].set_ylabel("Standard ROC-AUC")
    axes[1].set_title("Facebook OCN AUC under inference changes")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(frameon=False)
    fig.suptitle("OCN inference sensitivity on frozen Facebook checkpoints; error bars unused, per-seed values shown")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
