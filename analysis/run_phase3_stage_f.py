"""Stage F: context rerun, quality refresh, tables, figures, tests, and freeze artifacts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd

from lp_phase3.context_eval import run_context_sensitivity
from lp_phase3.cost import write_compute_cost
from lp_phase3.decompose import run_decomposition
from lp_phase3.finalize import assemble_final_tables, make_figures
from lp_phase3.postprocess import refresh_extra_seed_tables, write_seed_extension_tables
from lp_phase3.quality import degree_matching_tables, hard_negative_quality, write_degree_matching_diagnostics
from lp_phase3.robustness import cn_community_tables, topk_profiles
from lp_phase3.config import ALL_SEEDS, PHASE3_ROOT


def write_manifest(metrics: pd.DataFrame, elapsed: float, test_status: dict):
    payload = {
        "phase": "phase3",
        "created": "2026-12-24",
        "elapsed_seconds_stage_f": elapsed,
        "seeds_original": [42, 66, 328],
        "seeds_extra_frozen": [123, 2026],
        "ocn_main_context": "context_b",
        "ocn_validation_context": "val_union",
        "main_selection_metric": "validation_standard_roc_auc",
        "dm_protocol": "scheme_A_unordered_degree_pair",
        "hard_protocol": "heart_inspired_not_official_heart",
        "historical_outputs_preserved": [
            "results/facebook/",
            "analysis/findings.md",
            "analysis/phase1_v2/",
            "analysis/phase2/",
        ],
        "n_metric_rows": int(len(metrics)),
        "seeds_present": sorted(int(s) for s in metrics["split_seed"].unique()),
        "tests": test_status,
        "not_run": [
            "official CUDA/PyG/DGL OCN and Refined-GAE runs",
            "DM scheme B as a mixed protocol",
            "GAE-LR train-negative controls",
            "independent large hyperparameter search for each OCN ablation variant",
            "OCN factorial and feature fusion on extra seeds 123/2026",
        ],
        "outputs": {
            "findings": "analysis/phase3/findings_final.md",
            "protocol": "analysis/phase3/audit/evaluation_protocol_final.md",
            "tables": "analysis/phase3/tables/",
            "figures": "analysis/phase3/figures/",
        },
    }
    (PHASE3_ROOT / "run_manifest.json").write_text(json.dumps(payload, indent=2))
    return payload


def main():
    t0 = time.perf_counter()
    print("[stage F] refresh degree-matching and hard-negative quality on all frozen seeds", flush=True)
    quality, _ = degree_matching_tables()
    write_degree_matching_diagnostics(quality)
    hard_negative_quality()

    print("[stage F] rerun OCN context sensitivity on final checkpoints", flush=True)
    run_context_sensitivity(use_final_ocn=True)

    print("[stage F] refresh extra-seed CN groups and local ranking if predictions exist", flush=True)
    refresh_extra_seed_tables()

    print("[stage F] refresh decomposition/topk/cn-community from final predictions", flush=True)
    run_decomposition(seeds=ALL_SEEDS)
    topk_profiles(seeds=ALL_SEEDS)
    cn_community_tables(seeds=ALL_SEEDS)

    print("[stage F] assemble tables", flush=True)
    metrics, main = assemble_final_tables()
    write_seed_extension_tables(metrics)

    print("[stage F] compute cost", flush=True)
    write_compute_cost()

    print("[stage F] figures", flush=True)
    make_figures(metrics)

    elapsed = time.perf_counter() - t0
    write_manifest(metrics, elapsed, {"status": "pending_external_unittest"})
    print(f"Stage F assembly complete in {elapsed:.1f}s; main rows={len(main)}", flush=True)


if __name__ == "__main__":
    main()
