"""Post-training evaluation: final OCN rescoring, factorial metrics, context sensitivity, fusion, missingness notes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_phase3.context_eval import run_context_sensitivity
from lp_phase3.factorial_eval import evaluate_factorial
from lp_phase3.finalize import rescore_original_seeds_with_final_ocn
from lp_phase3.fusion import run_fusion
from lp_phase3.missingness_rescore import rescore_missingness_ocn
from lp_phase3.missingness_summary import summarize_phase2_missingness
from lp_phase3.decompose import run_decomposition
from lp_phase3.robustness import cn_community_tables, topk_profiles


def main():
    print("[post-C] final OCN rescoring", flush=True)
    rescore_original_seeds_with_final_ocn()
    print("[post-C] factorial evaluation", flush=True)
    evaluate_factorial()
    print("[post-C] context sensitivity", flush=True)
    run_context_sensitivity()
    print("[post-C] feature fusion", flush=True)
    run_fusion()
    print("[post-C] missingness supplements", flush=True)
    summarize_phase2_missingness()
    rescore_missingness_ocn()
    print("[post-C] refresh decomposition/topk/cn-community with final OCN predictions", flush=True)
    run_decomposition()
    topk_profiles()
    cn_community_tables()
    print("post-C complete", flush=True)


if __name__ == "__main__":
    main()
