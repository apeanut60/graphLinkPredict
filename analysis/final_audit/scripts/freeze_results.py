"""Freeze verified Stage-1 tables and write the SHA256 manifest."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from common import AUDIT, sha256_file, write_json

MAIN = [
    AUDIT / "numerical_verification" / "recomputed_main_summary.csv",
    AUDIT / "numerical_verification" / "recomputed_metrics.csv",
    AUDIT / "numerical_verification" / "findings_claim_check.csv",
    AUDIT / "negative_sampling" / "matched_positive_subset_summary.csv",
    AUDIT / "math_stats" / "auc_decomposition_summary.csv",
    AUDIT / "math_stats" / "cn_group_metrics.csv",
    AUDIT / "math_stats" / "paired_node2vec_struct.csv",
]
SUPPLEMENTARY = [
    AUDIT / "numerical_verification" / "historical_phase1_phase2_recompute.csv",
    AUDIT / "numerical_verification" / "topk_overlap.csv",
    AUDIT / "negative_sampling" / "hard_local_ranking_recomputed.csv",
    AUDIT / "ocn_audit" / "component_effects_means.csv",
    AUDIT / "ocn_audit" / "factorial_standard_rescore.csv",
    AUDIT / "refined_gae" / "score_degree_correlation_summary.csv",
]
CONDITIONAL = [
    AUDIT / "math_stats" / "fusion_gain_means.csv",
    AUDIT / "refined_gae" / "train_test_sampling_matrix_means.csv",
    AUDIT / "math_stats" / "missingness_source.csv",
    AUDIT / "ocn_audit" / "ocn_factorial_ablation_source.csv",
]
EXCLUDED = [
    AUDIT / "numerical_verification" / "comparison_vs_phase3_tables.csv",
]


def _copy(files, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in files:
        if src.exists():
            target = dest / src.name
            shutil.copy2(src, target)
            copied.append(target)
    return copied


def main() -> None:
    root = AUDIT / "final_results"
    copied = []
    copied += _copy(MAIN, root / "Main")
    copied += _copy(SUPPLEMENTARY, root / "Supplementary")
    copied += _copy(CONDITIONAL, root / "Conditional")
    copied += _copy(EXCLUDED, root / "Excluded")

    tracked = []
    for path in sorted(AUDIT.rglob("*")):
        if path.is_file() and path.name != "final_manifest.json":
            tracked.append(
                {
                    "path": str(path.relative_to(AUDIT)),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    payload = {
        "stage": "Stage 1 Final Experimental Audit",
        "status": "CONDITIONAL PASS",
        "git_commit": "unavailable",
        "retraining": False,
        "candidate_regeneration": False,
        "protocol_change": False,
        "n_files": len(tracked),
        "files": tracked,
    }
    write_json(AUDIT / "final_manifest.json", payload)
    print(f"froze {len(copied)} result files; manifested {len(tracked)} files")


if __name__ == "__main__":
    main()
