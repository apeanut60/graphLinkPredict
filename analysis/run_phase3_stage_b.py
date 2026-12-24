"""Stage B: matching quality, frozen-checkpoint rescoring, diagnostics, AUC decomposition."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd

from lp_phase3.config import ORIGINAL_SEEDS, PHASE3_ROOT
from lp_phase3.decompose import run_decomposition
from lp_phase3.diagnostics import score_degree_diagnostics, write_refined_diagnostics_md
from lp_phase3.evaluate import evaluate_historical_seed
from lp_phase3.quality import degree_matching_tables, hard_negative_quality, write_degree_matching_diagnostics
from lp_phase3.robustness import cn_community_tables, topk_profiles


def main():
    quality, _ = degree_matching_tables()
    write_degree_matching_diagnostics(quality)
    hard_negative_quality()
    metric_frames = []
    cn_frames = []
    local_frames = []
    for dataset in ("Facebook", "LastFM"):
        for seed in ORIGINAL_SEEDS:
            print(f"[stage B] {dataset} seed={seed}", flush=True)
            result = evaluate_historical_seed(dataset, seed, context_name="context_b")
            metric_frames.append(result["metrics"])
            cn_frames.append(result["cn"])
            local_frames.append(result["local"])
    metrics = pd.concat(metric_frames, ignore_index=True)
    cn = pd.concat(cn_frames, ignore_index=True)
    local = pd.concat(local_frames, ignore_index=True)
    (PHASE3_ROOT / "tables").mkdir(parents=True, exist_ok=True)
    metrics.to_csv(PHASE3_ROOT / "tables" / "historical_checkpoint_metrics.csv", index=False)
    cn.to_csv(PHASE3_ROOT / "tables" / "historical_checkpoint_cn_groups.csv", index=False)
    local.to_csv(PHASE3_ROOT / "hard_negatives" / "hard_negative_local_ranking_metrics.csv", index=False)
    metrics[metrics["setting"].isin(["standard", "degree_corrected", "degree_matched"])].to_csv(
        PHASE3_ROOT / "negative_sampling" / "negative_sampling_comparison.csv", index=False
    )
    metrics[metrics["setting"].isin(["hard_cn", "hard_path"])].to_csv(
        PHASE3_ROOT / "hard_negatives" / "hard_negative_global_metrics.csv", index=False
    )
    corr, _ = score_degree_diagnostics()
    write_refined_diagnostics_md(corr)
    run_decomposition()
    topk_profiles()
    cn_community_tables()
    print("Stage B complete", flush=True)


if __name__ == "__main__":
    main()
