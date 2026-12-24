"""End-to-end phase-1 analysis: unified scores, Exp 1, Exp 2, figures, tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .community import community_group, detect_communities
from .config import (
    ANALYSIS_ROOT,
    CN_GROUPS,
    DATASET_NAME,
    DEFAULT_SEEDS,
    DIM,
    EPOCHS,
    EVAL_SEED_OFFSET,
    FAMILY,
    HEURISTIC_MODELS,
    HISTORICAL_RESULTS,
    KATZ,
    LEARNED_MODELS,
    LR,
    MODELS,
    PATIENCE,
    SETTING_DEGREE_CORRECTED,
    SETTING_STANDARD,
    TOPK_DEFAULT,
)
from .data import load_facebook_edges, split_edges, stack_labeled
from .features import StructuralFeatures
from .interface import (
    assert_candidate_alignment,
    assert_split_integrity,
    historical_standard_wide,
    save_split_artifacts,
    wide_to_long,
    write_metadata,
)
from .metrics import (
    assign_cn_groups,
    evaluate_score_table,
    mean_std,
    overlap_at_k,
    safe_auc_ap,
    topk_indices,
)
from .models import fit_models, save_checkpoint, score_learned
from .plots import (
    plot_cn_group_performance,
    plot_community_group_performance,
    plot_degree_bias_delta,
    plot_degree_bias_performance,
    plot_degree_distribution,
    plot_prediction_overlap,
)
from .sampling import known_edge_keys, sample_degree_corrected_negatives


def _score_candidates(split, features, models, edges) -> dict[str, np.ndarray]:
    feat = features.transform(edges)
    scores = {name: feat[name].to_numpy(dtype=float) for name in HEURISTIC_MODELS}
    scores.update(score_learned(models, features, edges))
    return scores


def _wide_from_scores(seed, setting, pairs, labels, scores, degrees, cn) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "dataset": DATASET_NAME,
            "split_seed": seed,
            "setting": setting,
            "source": pairs[:, 0],
            "target": pairs[:, 1],
            "label": labels,
            "degree_source": degrees[pairs[:, 0]],
            "degree_target": degrees[pairs[:, 1]],
            "CN_count": cn,
        }
    )
    for model in MODELS:
        frame[model] = scores[model]
    return frame


def _group_metrics(wide: pd.DataFrame, group_values: np.ndarray, groups: tuple[str, ...], seed: int, setting: str):
    rows = []
    count_rows = []
    for group in groups:
        mask = group_values == group
        subset = wide.loc[mask]
        n_pos = int((subset.label == 1).sum())
        n_neg = int((subset.label == 0).sum())
        count_rows.append(
            {
                "split_seed": seed,
                "setting": setting,
                "group": group,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_total": int(mask.sum()),
            }
        )
        for model in MODELS:
            auc, ap, _, _ = safe_auc_ap(subset.label, subset[model]) if len(subset) else (np.nan, np.nan, 0, 0)
            rows.append(
                {
                    "split_seed": seed,
                    "setting": setting,
                    "group": group,
                    "model": model,
                    "family": FAMILY[model],
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "metric_defined": bool(np.isfinite(auc)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(count_rows)


def _summarize_metrics(metrics: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, part in metrics.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        auc_mean, auc_std = mean_std(part["auc"])
        ap_mean, ap_std = mean_std(part["ap"])
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "auc_mean": auc_mean,
                "auc_std": auc_std,
                "ap_mean": ap_mean,
                "ap_std": ap_std,
                "n_pos_mean": float(part["n_pos"].mean()),
                "n_neg_mean": float(part["n_neg"].mean()),
                "valid_runs": int(np.isfinite(part["auc"]).sum()),
                "n_runs": int(len(part)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _endpoint_rows(wide: pd.DataFrame) -> pd.DataFrame:
    left = wide[["split_seed", "setting", "label", "degree_source"]].rename(columns={"degree_source": "degree"})
    right = wide[["split_seed", "setting", "label", "degree_target"]].rename(columns={"degree_target": "degree"})
    return pd.concat([left, right], ignore_index=True)


def run_phase1(seeds=None, topk: int = TOPK_DEFAULT, device: str | None = None) -> dict:
    seeds = list(seeds or DEFAULT_SEEDS)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    n_nodes, edges, _, data_sha = load_facebook_edges()
    analysis = ANALYSIS_ROOT
    pred_dir = analysis / "predictions"
    art_dir = analysis / "artifacts"
    fig_dir = analysis / "figures"
    table_dir = analysis / "tables"
    exp1_dir = analysis / "exp1_degree_bias"
    exp2_dir = analysis / "exp2_structural"
    for path in (pred_dir, art_dir, fig_dir, table_dir, exp1_dir, exp2_dir):
        path.mkdir(parents=True, exist_ok=True)

    standard_metrics = []
    dc_metrics = []
    refit_standard_metrics = []
    cn_metrics = []
    cn_counts = []
    comm_metrics = []
    comm_counts = []
    comm_stats = []
    overlap_rows = []
    unique_rows = []
    unique_edge_rows = []
    integrity_rows = []
    repro_rows = []
    sampling_rows = []
    endpoint_frames = []
    val_cn_rows = []
    k_used_values = []

    for seed in seeds:
        print(f"[phase1] seed={seed}", flush=True)
        split = split_edges(n_nodes, edges, seed)
        seed_art = art_dir / f"seed_{seed}"
        save_split_artifacts(split, seed_art)
        features = StructuralFeatures(split.adjacency)

        # Validation CN counts are recorded before any test grouping decision.
        val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
        val_cn = features.common_neighbors(val_pairs)
        val_groups = assign_cn_groups(val_cn)
        for group in CN_GROUPS:
            mask = val_groups == group
            val_cn_rows.append(
                {
                    "split_seed": seed,
                    "group": group,
                    "n_pos": int(((val_labels == 1) & mask).sum()),
                    "n_neg": int(((val_labels == 0) & mask).sum()),
                }
            )

        historical = historical_standard_wide(seed)
        reconstructed_pairs, reconstructed_labels = stack_labeled(split.test_pos, split.test_neg)
        if not (
            np.array_equal(historical.source.to_numpy(), reconstructed_pairs[:, 0])
            and np.array_equal(historical.target.to_numpy(), reconstructed_pairs[:, 1])
            and np.array_equal(historical.label.to_numpy(), reconstructed_labels)
        ):
            raise AssertionError(f"Historical Standard candidates do not match reconstructed split for seed {seed}")

        standard_wide = _wide_from_scores(
            seed,
            SETTING_STANDARD,
            reconstructed_pairs,
            reconstructed_labels,
            {m: historical[m].to_numpy(dtype=float) for m in MODELS},
            split.degrees,
            historical["CN_count"].to_numpy(),
        )
        # Recompute CN from the train graph and require agreement with saved scores.
        recomputed_cn = features.common_neighbors(reconstructed_pairs)
        if not np.array_equal(recomputed_cn, np.rint(standard_wide.CN_count.to_numpy()).astype(int)):
            raise AssertionError("Saved CN_count does not match train-graph common neighbors")
        standard_wide["CN_count"] = recomputed_cn
        assert_candidate_alignment(standard_wide)
        integrity = assert_split_integrity(split, standard_wide)
        integrity["split_seed"] = seed
        integrity["setting"] = SETTING_STANDARD
        integrity_rows.append(integrity)

        eval_seed = EVAL_SEED_OFFSET + seed
        forbidden = known_edge_keys(split.full_edges, split.n_nodes)
        rng = np.random.default_rng(eval_seed)
        dc_neg, sample_meta = sample_degree_corrected_negatives(
            split.degrees, n_needed=len(split.test_pos), forbidden_keys=forbidden, rng=rng
        )
        sample_meta.update({"split_seed": seed, "eval_seed": eval_seed, "n_needed": int(len(split.test_pos))})
        sampling_rows.append(sample_meta)
        dc_pairs, dc_labels = stack_labeled(split.test_pos, dc_neg)

        models = fit_models(split, features, device=device)
        save_checkpoint(models, seed_art / "checkpoint.pkl")
        write_metadata(
            seed_art / "model_config.json",
            {
                "dataset": DATASET_NAME,
                "data_sha256": data_sha,
                "split_seed": seed,
                "eval_seed": eval_seed,
                "checkpoint_id": models.checkpoint_id,
                "refit_reason": "Original notebook did not save checkpoints; models were refit with the same split, seeds, and hyperparameters solely to score new candidate pairs.",
                "dim": DIM,
                "epochs": EPOCHS,
                "patience": PATIENCE,
                "lr": LR,
                "katz": KATZ,
                "gae_best_epoch": models.gae_epoch,
                "gae_val_auc": models.gae_val_auc,
                "train_graph_id": split.train_graph_id,
                "n_structure_edges": int(len(split.structure_edges)),
                "n_test_pos": int(len(split.test_pos)),
                "device": device,
            },
        )

        # Reproducibility check: refit scores on the original Standard candidates.
        refit_standard_scores = _score_candidates(split, features, models, reconstructed_pairs)
        for model in MODELS:
            hist = standard_wide[model].to_numpy(dtype=float)
            refit = np.asarray(refit_standard_scores[model], dtype=float)
            auc_hist, ap_hist, n_pos, n_neg = safe_auc_ap(reconstructed_labels, hist)
            auc_refit, ap_refit, _, _ = safe_auc_ap(reconstructed_labels, refit)
            repro_rows.append(
                {
                    "split_seed": seed,
                    "model": model,
                    "max_abs_score_diff": float(np.max(np.abs(hist - refit))),
                    "score_corr": float(np.corrcoef(hist, refit)[0, 1]),
                    "auc_historical": auc_hist,
                    "auc_refit": auc_refit,
                    "ap_historical": ap_hist,
                    "ap_refit": ap_refit,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                }
            )
        refit_standard_eval = evaluate_score_table(
            pd.DataFrame({"label": reconstructed_labels, **refit_standard_scores}), MODELS
        )
        refit_standard_eval["split_seed"] = seed
        refit_standard_eval["setting"] = "standard_refit"
        refit_standard_metrics.append(refit_standard_eval)

        dc_scores = _score_candidates(split, features, models, dc_pairs)
        dc_cn = features.common_neighbors(dc_pairs)
        dc_wide = _wide_from_scores(
            seed, SETTING_DEGREE_CORRECTED, dc_pairs, dc_labels, dc_scores, split.degrees, dc_cn
        )
        assert_candidate_alignment(dc_wide)
        dc_integrity = assert_split_integrity_degree_corrected(split, dc_wide)
        dc_integrity["split_seed"] = seed
        dc_integrity["setting"] = SETTING_DEGREE_CORRECTED
        integrity_rows.append(dc_integrity)

        # Persist unified long tables. Historical Standard scores are not overwritten.
        std_long = wide_to_long(standard_wide, SETTING_STANDARD, eval_seed=seed, checkpoint_id="historical_notebook_scores")
        dc_long = wide_to_long(dc_wide, SETTING_DEGREE_CORRECTED, eval_seed=eval_seed, checkpoint_id=models.checkpoint_id)
        std_long.to_csv(pred_dir / f"standard_seed_{seed}.csv.gz", index=False, compression="gzip")
        dc_long.to_csv(pred_dir / f"degree_corrected_seed_{seed}.csv.gz", index=False, compression="gzip")
        standard_wide.to_csv(pred_dir / f"standard_wide_seed_{seed}.csv.gz", index=False, compression="gzip")
        dc_wide.to_csv(pred_dir / f"degree_corrected_wide_seed_{seed}.csv.gz", index=False, compression="gzip")

        std_eval = evaluate_score_table(standard_wide, MODELS)
        std_eval["split_seed"] = seed
        std_eval["setting"] = SETTING_STANDARD
        standard_metrics.append(std_eval)
        dc_eval = evaluate_score_table(dc_wide, MODELS)
        dc_eval["split_seed"] = seed
        dc_eval["setting"] = SETTING_DEGREE_CORRECTED
        dc_metrics.append(dc_eval)

        endpoint_frames.append(_endpoint_rows(standard_wide))
        endpoint_frames.append(_endpoint_rows(dc_wide))

        # Exp 2 uses the Standard candidate set only.
        cn_group_values = assign_cn_groups(standard_wide.CN_count.to_numpy())
        g_metrics, g_counts = _group_metrics(standard_wide, cn_group_values, CN_GROUPS, seed, SETTING_STANDARD)
        cn_metrics.append(g_metrics)
        cn_counts.append(g_counts)

        labels_comm, stats = detect_communities(split.n_nodes, split.structure_edges, seed=seed)
        stats["split_seed"] = seed
        stats["train_graph_id"] = split.train_graph_id
        comm_stats.append(stats)
        np.save(seed_art / "louvain_labels.npy", labels_comm)
        comm_values = community_group(labels_comm, reconstructed_pairs)
        c_metrics, c_counts = _group_metrics(
            standard_wide, comm_values, ("intra", "inter"), seed, SETTING_STANDARD
        )
        comm_metrics.append(c_metrics)
        comm_counts.append(c_counts)

        # Complementarity on the Standard candidate set.
        sources = standard_wide.source.to_numpy()
        targets = standard_wide.target.to_numpy()
        labels_std = standard_wide.label.to_numpy()
        top_sets = {}
        actual_ks = []
        for model in MODELS:
            idx, k_used = topk_indices(standard_wide[model].to_numpy(), sources, targets, topk)
            top_sets[model] = idx
            actual_ks.append(k_used)
        if len(set(actual_ks)) != 1:
            raise AssertionError("Top-K size differed across models")
        k_used = actual_ks[0]
        k_used_values.append(k_used)
        for a in MODELS:
            correct_a = set(top_sets[a][labels_std[top_sets[a]] == 1].tolist())
            others = set()
            for b in MODELS:
                overlap_rows.append(
                    {
                        "split_seed": seed,
                        "model_a": a,
                        "model_b": b,
                        "k_requested": topk,
                        "k_used": k_used,
                        "overlap": overlap_at_k(top_sets[a], top_sets[b], k_used),
                    }
                )
                if a != b:
                    others |= set(top_sets[b].tolist())
            unique_idx = [i for i in top_sets[a].tolist() if i not in others]
            unique_correct = [i for i in unique_idx if labels_std[i] == 1]
            unique_rows.append(
                {
                    "split_seed": seed,
                    "model": a,
                    "k_requested": topk,
                    "k_used": k_used,
                    "n_correct_in_topk": int(len(correct_a)),
                    "n_unique_topk": int(len(unique_idx)),
                    "n_unique_correct": int(len(unique_correct)),
                    "unique_correct_mean_cn": float(np.mean(standard_wide.CN_count.to_numpy()[unique_correct]))
                    if unique_correct
                    else np.nan,
                    "unique_correct_intra_fraction": float(np.mean(comm_values[unique_correct] == "intra"))
                    if unique_correct
                    else np.nan,
                    "unique_correct_mean_degree_source": float(np.mean(standard_wide.degree_source.to_numpy()[unique_correct]))
                    if unique_correct
                    else np.nan,
                    "unique_correct_mean_degree_target": float(np.mean(standard_wide.degree_target.to_numpy()[unique_correct]))
                    if unique_correct
                    else np.nan,
                }
            )
            for i in unique_correct:
                unique_edge_rows.append(
                    {
                        "split_seed": seed,
                        "model": a,
                        "source": int(sources[i]),
                        "target": int(targets[i]),
                        "score": float(standard_wide[a].iloc[i]),
                        "CN_count": int(standard_wide.CN_count.iloc[i]),
                        "community_group": comm_values[i],
                        "degree_source": int(standard_wide.degree_source.iloc[i]),
                        "degree_target": int(standard_wide.degree_target.iloc[i]),
                    }
                )

        write_metadata(
            seed_art / "run_metadata.json",
            {
                "dataset": DATASET_NAME,
                "split_seed": seed,
                "eval_seed": eval_seed,
                "train_graph_id": split.train_graph_id,
                "checkpoint_id": models.checkpoint_id,
                "historical_standard_scores": str(HISTORICAL_RESULTS / f"scores_seed_{seed}.csv.gz"),
                "standard_candidates": "historical notebook random test split",
                "degree_corrected_negatives": sample_meta,
                "k_requested": topk,
                "k_used": k_used,
            },
        )

    standard_metrics = pd.concat(standard_metrics, ignore_index=True)
    dc_metrics = pd.concat(dc_metrics, ignore_index=True)
    exp1_metrics = pd.concat([standard_metrics, dc_metrics], ignore_index=True)
    exp1_summary = _summarize_metrics(exp1_metrics, ["setting", "model"])
    delta_rows = []
    for model in MODELS:
        deltas_auc = []
        deltas_ap = []
        for seed in seeds:
            a = standard_metrics[(standard_metrics.split_seed == seed) & (standard_metrics.model == model)].iloc[0]
            b = dc_metrics[(dc_metrics.split_seed == seed) & (dc_metrics.model == model)].iloc[0]
            deltas_auc.append(b.auc - a.auc)
            deltas_ap.append(b.ap - a.ap)
            delta_rows.append(
                {
                    "split_seed": seed,
                    "model": model,
                    "auc_standard": a.auc,
                    "auc_degree_corrected": b.auc,
                    "auc_delta": b.auc - a.auc,
                    "ap_standard": a.ap,
                    "ap_degree_corrected": b.ap,
                    "ap_delta": b.ap - a.ap,
                }
            )
    delta_per_seed = pd.DataFrame(delta_rows)
    delta_summary_rows = []
    for model in MODELS:
        part = delta_per_seed[delta_per_seed.model == model]
        auc_mean, auc_std = mean_std(part.auc_delta)
        ap_mean, ap_std = mean_std(part.ap_delta)
        delta_summary_rows.append(
            {
                "model": model,
                "auc_delta_mean": auc_mean,
                "auc_delta_std": auc_std,
                "ap_delta_mean": ap_mean,
                "ap_delta_std": ap_std,
            }
        )
    delta_summary = pd.DataFrame(delta_summary_rows)

    cn_metrics = pd.concat(cn_metrics, ignore_index=True)
    cn_counts = pd.concat(cn_counts, ignore_index=True)
    cn_summary = _summarize_metrics(cn_metrics, ["group", "model"])
    comm_metrics = pd.concat(comm_metrics, ignore_index=True)
    comm_counts = pd.concat(comm_counts, ignore_index=True)
    comm_summary = _summarize_metrics(comm_metrics, ["group", "model"])
    comm_stats = pd.DataFrame(comm_stats)
    overlap = pd.DataFrame(overlap_rows)
    unique = pd.DataFrame(unique_rows)
    unique_edges = pd.DataFrame(unique_edge_rows)
    endpoints = pd.concat(endpoint_frames, ignore_index=True)
    repro = pd.DataFrame(repro_rows)
    integrity = pd.DataFrame(integrity_rows)
    sampling = pd.DataFrame(sampling_rows)
    val_cn = pd.DataFrame(val_cn_rows)
    refit_standard = pd.concat(refit_standard_metrics, ignore_index=True)

    overlap_mean = (
        overlap.groupby(["model_a", "model_b"], sort=False)["overlap"].mean().unstack("model_b").reindex(index=MODELS, columns=MODELS)
    )
    unique_summary = (
        unique.groupby("model", sort=False)[
            ["n_correct_in_topk", "n_unique_topk", "n_unique_correct", "unique_correct_mean_cn", "unique_correct_intra_fraction"]
        ]
        .mean()
        .reindex(MODELS)
        .reset_index()
    )

    # Persist tables.
    exp1_metrics.to_csv(exp1_dir / "metrics_per_seed.csv", index=False)
    exp1_summary.to_csv(exp1_dir / "metrics_summary.csv", index=False)
    delta_per_seed.to_csv(exp1_dir / "delta_per_seed.csv", index=False)
    delta_summary.to_csv(exp1_dir / "delta_summary.csv", index=False)
    sampling.to_csv(exp1_dir / "sampling_log.csv", index=False)
    endpoints.to_csv(exp1_dir / "endpoint_degrees.csv.gz", index=False, compression="gzip")
    exp1_summary.to_csv(table_dir / "exp1_metrics_summary.csv", index=False)
    delta_summary.to_csv(table_dir / "exp1_delta_summary.csv", index=False)

    cn_counts.to_csv(exp2_dir / "cn_group_counts.csv", index=False)
    cn_metrics.to_csv(exp2_dir / "cn_group_metrics_per_seed.csv", index=False)
    cn_summary.to_csv(exp2_dir / "cn_group_metrics.csv", index=False)
    val_cn.to_csv(exp2_dir / "cn_group_validation_counts.csv", index=False)
    comm_stats.to_csv(exp2_dir / "community_statistics.csv", index=False)
    comm_counts.to_csv(exp2_dir / "community_group_counts.csv", index=False)
    comm_metrics.to_csv(exp2_dir / "community_group_metrics_per_seed.csv", index=False)
    comm_summary.to_csv(exp2_dir / "community_group_metrics.csv", index=False)
    overlap.to_csv(exp2_dir / "prediction_overlap.csv", index=False)
    overlap_mean.to_csv(exp2_dir / "prediction_overlap_mean.csv")
    unique.to_csv(exp2_dir / "unique_correct_predictions.csv", index=False)
    unique_summary.to_csv(exp2_dir / "unique_correct_summary.csv", index=False)
    unique_edges.to_csv(exp2_dir / "unique_correct_edges.csv", index=False)
    cn_counts.to_csv(table_dir / "cn_group_counts.csv", index=False)
    cn_summary.to_csv(table_dir / "cn_group_metrics.csv", index=False)
    comm_stats.to_csv(table_dir / "community_statistics.csv", index=False)
    comm_summary.to_csv(table_dir / "community_group_metrics.csv", index=False)
    overlap.to_csv(table_dir / "prediction_overlap.csv", index=False)
    unique.to_csv(table_dir / "unique_correct_predictions.csv", index=False)

    repro.to_csv(table_dir / "refit_vs_historical_standard.csv", index=False)
    integrity.to_csv(table_dir / "integrity_checks.csv", index=False)
    refit_standard.to_csv(table_dir / "standard_refit_metrics.csv", index=False)
    pd.DataFrame({"split_seed": seeds, "k_requested": topk, "k_used": k_used_values}).to_csv(
        table_dir / "topk_settings.csv", index=False
    )

    k_used = int(k_used_values[0]) if k_used_values else topk
    plot_degree_distribution(endpoints, fig_dir / "degree_distribution.png")
    plot_degree_bias_performance(exp1_summary, fig_dir / "degree_bias_performance.png")
    plot_degree_bias_delta(delta_summary, fig_dir / "degree_bias_delta.png")
    plot_cn_group_performance(cn_summary, cn_counts, fig_dir / "cn_group_performance.png")
    plot_community_group_performance(comm_summary, comm_counts, fig_dir / "community_group_performance.png")
    plot_prediction_overlap(overlap_mean, fig_dir / "prediction_overlap.png", k_used=k_used)

    # Copy requested filenames into experiment folders as well.
    for name in ("degree_distribution.png", "degree_bias_performance.png", "degree_bias_delta.png"):
        (exp1_dir / name).write_bytes((fig_dir / name).read_bytes())
    for name in ("cn_group_performance.png", "community_group_performance.png", "prediction_overlap.png"):
        (exp2_dir / name).write_bytes((fig_dir / name).read_bytes())

    result = {
        "seeds": seeds,
        "k_used": k_used,
        "exp1_summary": exp1_summary,
        "delta_summary": delta_summary,
        "cn_summary": cn_summary,
        "comm_summary": comm_summary,
        "repro": repro,
        "integrity": integrity,
    }
    (analysis / "tables" / "run_summary.json").write_text(
        json.dumps({"seeds": seeds, "k_used": k_used, "n_models": len(MODELS)}, indent=2),
        encoding="utf-8",
    )
    return result


def assert_split_integrity_degree_corrected(split, wide: pd.DataFrame) -> dict:
    from .data import pair_keys

    full = set(map(int, pair_keys(split.full_edges, split.n_nodes)))
    structure = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
    pos = wide[wide.label == 1][["source", "target"]].to_numpy()
    neg = wide[wide.label == 0][["source", "target"]].to_numpy()
    pos_keys = set(map(int, pair_keys(pos, split.n_nodes)))
    neg_keys = set(map(int, pair_keys(neg, split.n_nodes)))
    reconstructed_pos = set(map(int, pair_keys(split.test_pos, split.n_nodes)))
    report = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "pos_neg_overlap": int(len(pos_keys & neg_keys)),
        "neg_in_full_edges": int(len(neg_keys & full)),
        "pos_missing_from_full_edges": int(len(pos_keys - full)),
        "pos_in_structure_graph": int(len(pos_keys & structure)),
        "neg_in_structure_graph": int(len(neg_keys & structure)),
        "positives_match_reconstructed_test": pos_keys == reconstructed_pos,
        "canonical_pairs": bool((wide.source < wide.target).all()),
        "n_neg_equals_n_pos": int(len(pos) == len(neg)),
    }
    failures = []
    for key in (
        "pos_neg_overlap",
        "neg_in_full_edges",
        "pos_missing_from_full_edges",
        "pos_in_structure_graph",
        "neg_in_structure_graph",
    ):
        if report[key] != 0:
            failures.append(key)
    if not report["positives_match_reconstructed_test"] or not report["canonical_pairs"] or not report["n_neg_equals_n_pos"]:
        failures.append("candidate_set")
    if failures:
        raise AssertionError(f"Degree-corrected integrity failed: {failures} | {report}")
    return report
