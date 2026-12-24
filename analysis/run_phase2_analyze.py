"""Run phase-2 analysis, ablation, missingness, figures, and collect tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd

from lp_phase2.ablation import run_ablation
from lp_phase2.analyze import (
    group_metrics,
    load_wide,
    paired_deltas,
    ranking_table,
    structural_profiles,
    summarize_metrics,
    topk_checks_and_metrics,
)
from lp_phase2.config import DEFAULT_SEEDS, MAIN_MODELS, PHASE2_ROOT
from lp_phase2.missingness import run_missingness
from lp_phase2.plots import (
    plot_ablation,
    plot_cn_groups,
    plot_cost,
    plot_cross_rankings,
    plot_dataset_structure,
    plot_degree_bias,
    plot_missingness,
    plot_topk_profiles,
)


def collect_main_metrics():
    fb = pd.read_csv(PHASE2_ROOT / "tables" / "facebook_rescored_metrics.csv")
    lf = pd.read_csv(PHASE2_ROOT / "tables" / "lastfm_metrics.csv")
    fb_main = fb[fb.variant.isin(["main", "union"])].copy()
    fb_main.loc[fb_main.model == "OCN", "variant"] = "main"
    metrics = pd.concat([fb_main, lf], ignore_index=True)
    metrics.to_csv(PHASE2_ROOT / "tables" / "all_main_metrics.csv", index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(PHASE2_ROOT / "cross_dataset" / "cross_dataset_auc_ap.csv", index=False)
    summary.to_csv(PHASE2_ROOT / "tables" / "cross_dataset_auc_ap.csv", index=False)
    ranking_table(summary).to_csv(PHASE2_ROOT / "tables" / "cross_dataset_rankings.csv", index=False)
    paired_deltas(metrics).to_csv(PHASE2_ROOT / "tables" / "paired_auc_deltas_vs_ra.csv", index=False)
    return metrics, summary


def main(run_ablation_flag=True, run_missing_flag=True):
    (PHASE2_ROOT / "cross_dataset").mkdir(parents=True, exist_ok=True)
    (PHASE2_ROOT / "topk_structure").mkdir(parents=True, exist_ok=True)
    (PHASE2_ROOT / "figures").mkdir(parents=True, exist_ok=True)
    metrics, summary = collect_main_metrics()

    topk_metrics, overlap, checks, unique = topk_checks_and_metrics()
    topk_metrics.to_csv(PHASE2_ROOT / "topk_structure" / "topk_metrics.csv", index=False)
    overlap.to_csv(PHASE2_ROOT / "topk_structure" / "topk_overlap.csv", index=False)
    checks.to_csv(PHASE2_ROOT / "topk_structure" / "topk_alignment_checks.csv", index=False)
    unique.to_csv(PHASE2_ROOT / "topk_structure" / "topk_unique_correct.csv", index=False)

    profiles, unique_profiles = structural_profiles()
    profiles.to_csv(PHASE2_ROOT / "topk_structure" / "topk_structural_profiles.csv", index=False)
    unique_profiles.to_csv(PHASE2_ROOT / "topk_structure" / "unique_correct_edge_profiles.csv", index=False)

    cn, comm, cross, counts = group_metrics()
    cn.to_csv(PHASE2_ROOT / "tables" / "cn_group_metrics.csv", index=False)
    comm.to_csv(PHASE2_ROOT / "tables" / "community_group_metrics.csv", index=False)
    cross.to_csv(PHASE2_ROOT / "tables" / "cn_community_cross_metrics.csv", index=False)
    counts.to_csv(PHASE2_ROOT / "tables" / "cn_community_counts.csv", index=False)

    stats = pd.read_csv(PHASE2_ROOT / "datasets" / "dataset_statistics.csv")
    plot_dataset_structure(stats, PHASE2_ROOT / "figures" / "dataset_structure.png")
    plot_cross_rankings(summary, PHASE2_ROOT / "figures" / "cross_dataset_rankings.png")
    plot_cross_rankings(summary, PHASE2_ROOT / "cross_dataset" / "cross_dataset_rankings.png")
    plot_degree_bias(summary, PHASE2_ROOT / "figures" / "cross_dataset_degree_bias.png")
    plot_degree_bias(summary, PHASE2_ROOT / "cross_dataset" / "cross_dataset_degree_bias.png")
    plot_cn_groups(cn, PHASE2_ROOT / "figures" / "cross_dataset_cn_groups.png")
    plot_cn_groups(cn, PHASE2_ROOT / "cross_dataset" / "cross_dataset_cn_groups.png")
    plot_topk_profiles(profiles, PHASE2_ROOT / "figures" / "topk_structural_distributions.png")
    plot_topk_profiles(profiles, PHASE2_ROOT / "topk_structure" / "topk_structural_distributions.png")

    if run_ablation_flag:
        abl_metrics, abl_cn, abl_comm, abl_cost = run_ablation()
        plot_ablation(
            abl_metrics,
            abl_cn,
            abl_cost,
            PHASE2_ROOT / "figures" / "ocn_ablation_performance.png",
            PHASE2_ROOT / "figures" / "ocn_ablation_cost.png",
        )
        abl_metrics.to_csv(PHASE2_ROOT / "ocn_ablation" / "ocn_ablation_metrics.csv", index=False)

    if run_missing_flag:
        miss_metrics, miss_struct = run_missingness()
        plot_missingness(miss_metrics, PHASE2_ROOT / "figures" / "missingness_robustness.png")

    print("analysis tables written", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-missingness", action="store_true")
    args = parser.parse_args()
    main(run_ablation_flag=not args.skip_ablation, run_missing_flag=not args.skip_missingness)
