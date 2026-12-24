"""Assemble final tables, figures, missingness notes, and compute-cost summaries."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lp_analysis.metrics import mean_std, safe_auc_ap
from lp_v2.ocn import OCNModel

from .candidates import load_frozen
from .config import ALL_SEEDS, MAIN_MODELS, ORIGINAL_SEEDS, PHASE2_ROOT, PHASE3_ROOT
from .evaluate import setting_candidates
from .final_eval import summarize_metrics
from .load import load_split_bundle, phase3_seed_dir
from .ocn_context import score_in_context
from .plots import (
    plot_auc_heatmaps,
    plot_component_effects,
    plot_factorial,
    plot_fusion_gain,
    plot_hard_negatives,
    plot_negative_sampling_comparison,
    plot_score_distributions,
    plot_embedding_norm,
    plot_train_test_matrix,
    plot_within_between,
)


def rescore_original_seeds_with_final_ocn() -> pd.DataFrame:
    from .evaluate import evaluate_historical_seed

    frames = []
    cn_frames = []
    local_frames = []
    for dataset in ("Facebook", "LastFM"):
        for seed in ORIGINAL_SEEDS:
            _, split, _ = load_split_bundle(dataset, seed)
            ocn = OCNModel.load_checkpoint(phase3_seed_dir(dataset, seed) / "ocn.pt", split.adjacency)
            result = evaluate_historical_seed(dataset, seed, ocn_model=ocn, context_name="context_b")
            frames.append(result["metrics"])
            cn_frames.append(result["cn"])
            local_frames.append(result["local"])
            print(f"[final OCN] {dataset} seed={seed} checkpoint={ocn.checkpoint_id}", flush=True)
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(PHASE3_ROOT / "tables" / "final_protocol_metrics_original_seeds.csv", index=False)
    pd.concat(cn_frames, ignore_index=True).to_csv(PHASE3_ROOT / "tables" / "final_cn_group_results_original_seeds.csv", index=False)
    pd.concat(local_frames, ignore_index=True).to_csv(
        PHASE3_ROOT / "hard_negatives" / "hard_negative_local_ranking_metrics_final_ocn.csv", index=False
    )
    return metrics


def assemble_final_tables():
    original = pd.read_csv(PHASE3_ROOT / "tables" / "final_protocol_metrics_original_seeds.csv")
    extra_path = PHASE3_ROOT / "seed_extension" / "extra_seed_metrics.csv"
    extra = pd.read_csv(extra_path) if extra_path.exists() else pd.DataFrame()
    metrics = pd.concat([original, extra], ignore_index=True) if not extra.empty else original
    metrics.to_csv(PHASE3_ROOT / "tables" / "all_final_protocol_metrics.csv", index=False)

    main3 = summarize_metrics(metrics, ORIGINAL_SEEDS)
    main3["seed_set"] = "original_3"
    frames = [main3]
    extra_seeds_present = sorted(set(metrics["split_seed"]).intersection(set(ALL_SEEDS) - set(ORIGINAL_SEEDS)))
    if extra_seeds_present:
        main5 = summarize_metrics(metrics, ALL_SEEDS)
        main5["seed_set"] = "all_5"
        frames.append(main5)
    main_out = pd.concat(frames, ignore_index=True)
    # Main table keeps only the five frozen evaluation settings.
    main_out = main_out[main_out["evaluation_protocol"].isin(
        ["standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"]
    )]
    main_out.to_csv(PHASE3_ROOT / "tables" / "final_main_results.csv", index=False)

    cn_path = PHASE3_ROOT / "tables" / "final_cn_group_results.csv"
    if not cn_path.exists():
        pd.read_csv(PHASE3_ROOT / "tables" / "final_cn_group_results_original_seeds.csv").to_csv(cn_path, index=False)

    factorial = PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_ablation.csv"
    if factorial.exists():
        fact = pd.read_csv(factorial)
        fact["seed_set"] = "original_3"
        fact["inference_context"] = "context_b"
        fact.to_csv(PHASE3_ROOT / "tables" / "final_ocn_ablation_results.csv", index=False)

    hard = metrics[metrics["setting"].isin(["hard_cn", "hard_path"])].copy()
    hard["seed_set"] = np.where(hard["split_seed"].isin(ORIGINAL_SEEDS), "original_3", "extra_2")
    hard.to_csv(PHASE3_ROOT / "tables" / "final_hard_negative_results.csv", index=False)

    fusion = PHASE3_ROOT / "feature_fusion" / "feature_fusion_metrics.csv"
    if fusion.exists():
        fusion_frame = pd.read_csv(fusion)
        fusion_frame["seed_set"] = "original_3"
        fusion_frame.to_csv(PHASE3_ROOT / "tables" / "final_feature_fusion_results.csv", index=False)

    robust_frames = []
    missing_abs = PHASE3_ROOT / "robustness" / "missingness_absolute_and_drop.csv"
    if missing_abs.exists():
        missing = pd.read_csv(missing_abs)
        missing["result_family"] = "missingness_phase2_protocol_auxiliary"
        robust_frames.append(missing)
    missing_ocn = PHASE3_ROOT / "robustness" / "missingness_ocn_context_b_rescore.csv"
    if missing_ocn.exists():
        ocn_miss = pd.read_csv(missing_ocn)
        ocn_miss["result_family"] = "missingness_ocn_historical_checkpoint_context_b"
        robust_frames.append(ocn_miss)
    cn_comm = PHASE3_ROOT / "robustness" / "cn_community_results.csv"
    if cn_comm.exists():
        comm = pd.read_csv(cn_comm)
        comm["result_family"] = "cn_community"
        robust_frames.append(comm)
    topk = PHASE3_ROOT / "robustness" / "topk_structure_profiles.csv"
    if topk.exists():
        profile = pd.read_csv(topk)
        profile["result_family"] = "topk_structure_profile"
        robust_frames.append(profile)
    if robust_frames:
        pd.concat(robust_frames, ignore_index=True, sort=False).to_csv(
            PHASE3_ROOT / "tables" / "final_robustness_results.csv", index=False
        )

    # Refresh protocol-comparison tables from the final main metrics.
    std_settings = ["standard", "degree_corrected", "degree_matched"]
    metrics[metrics["setting"].isin(std_settings)].to_csv(
        PHASE3_ROOT / "negative_sampling" / "negative_sampling_comparison.csv", index=False
    )
    metrics[metrics["setting"].isin(["hard_cn", "hard_path"])].to_csv(
        PHASE3_ROOT / "hard_negatives" / "hard_negative_global_metrics.csv", index=False
    )
    return metrics, main_out


def make_figures(metrics: pd.DataFrame):
    fig_dir = PHASE3_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_negative_sampling_comparison(metrics, fig_dir / "negative_sampling_comparison.png")
    plot_hard_negatives(metrics, fig_dir / "hard_negative_comparison.png")
    dist = PHASE3_ROOT / "refined_gae_diagnostics" / "score_distributions.csv"
    if dist.exists():
        plot_score_distributions(pd.read_csv(dist), fig_dir / "score_distributions.png")
    corr = PHASE3_ROOT / "refined_gae_diagnostics" / "score_degree_correlations.csv"
    if corr.exists():
        plot_embedding_norm(pd.read_csv(corr), fig_dir / "embedding_norm_vs_degree.png")
    matrix = PHASE3_ROOT / "refined_gae_diagnostics" / "train_test_sampling_matrix.csv"
    if matrix.exists():
        plot_train_test_matrix(pd.read_csv(matrix), fig_dir / "train_test_sampling_matrix.png")
    ablation = PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_ablation.csv"
    if ablation.exists():
        plot_factorial(pd.read_csv(ablation), fig_dir / "ocn_factorial_ablation.png")
    effects = PHASE3_ROOT / "ocn_factorial" / "ocn_component_effects.csv"
    if effects.exists():
        plot_component_effects(pd.read_csv(effects), fig_dir / "ocn_component_effects.png")
    gains = PHASE3_ROOT / "feature_fusion" / "embedding_incremental_gain.csv"
    if gains.exists():
        plot_fusion_gain(pd.read_csv(gains), fig_dir / "embedding_incremental_gain.png")
    cells = PHASE3_ROOT / "auc_decomposition" / "auc_decomposition_cells.csv"
    summary = PHASE3_ROOT / "auc_decomposition" / "auc_decomposition_summary.csv"
    if cells.exists():
        plot_auc_heatmaps(pd.read_csv(cells), fig_dir / "auc_group_pair_heatmaps.png")
    if summary.exists():
        plot_within_between(pd.read_csv(summary), fig_dir / "auc_within_between_contribution.png")
    # Required copies in task-specific folders.
    copies = {
        fig_dir / "negative_sampling_comparison.png": PHASE3_ROOT / "negative_sampling" / "negative_sampling_comparison.png",
        fig_dir / "hard_negative_comparison.png": PHASE3_ROOT / "hard_negatives" / "hard_negative_comparison.png",
        fig_dir / "score_distributions.png": PHASE3_ROOT / "refined_gae_diagnostics" / "score_distributions.png",
        fig_dir / "embedding_norm_vs_degree.png": PHASE3_ROOT / "refined_gae_diagnostics" / "embedding_norm_vs_degree.png",
        fig_dir / "train_test_sampling_matrix.png": PHASE3_ROOT / "refined_gae_diagnostics" / "train_test_sampling_matrix.png",
        fig_dir / "ocn_factorial_ablation.png": PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_ablation.png",
        fig_dir / "ocn_component_effects.png": PHASE3_ROOT / "ocn_factorial" / "ocn_component_effects.png",
        fig_dir / "embedding_incremental_gain.png": PHASE3_ROOT / "feature_fusion" / "embedding_incremental_gain.png",
        fig_dir / "auc_group_pair_heatmaps.png": PHASE3_ROOT / "auc_decomposition" / "auc_group_pair_heatmaps.png",
        fig_dir / "auc_within_between_contribution.png": PHASE3_ROOT / "auc_decomposition" / "auc_within_between_contribution.png",
    }
    for src, dst in copies.items():
        if src.exists():
            dst.write_bytes(src.read_bytes())
            pdf = src.with_suffix(".pdf")
            if pdf.exists():
                dst.with_suffix(".pdf").write_bytes(pdf.read_bytes())
