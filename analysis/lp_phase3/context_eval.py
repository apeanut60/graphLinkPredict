"""OCN context sensitivity on frozen historical checkpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.data import stack_labeled
from lp_analysis.metrics import safe_auc_ap, topk_indices

from .candidates import load_frozen
from .config import ORIGINAL_SEEDS, PHASE3_ROOT
from lp_v2.ocn import OCNModel

from .load import load_historical_models, load_split_bundle, phase3_seed_dir
from .ocn_context import (
    reference_context_scores,
    score_agreement,
    score_in_context,
    two_pass_chunked_scores,
)


def run_context_sensitivity(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS, use_final_ocn: bool = True):
    rows = []
    score_rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, _ = load_split_bundle(dataset, seed)
            models = load_historical_models(dataset, seed, split)
            final_path = phase3_seed_dir(dataset, seed) / "ocn.pt"
            if use_final_ocn and final_path.exists():
                model = OCNModel.load_checkpoint(final_path, split.adjacency)
            else:
                model = models["ocn_historical"]
            frozen = load_frozen(dataset, seed)
            payload = frozen["payload"]
            std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
            context_a = payload["context_a"]
            context_b = payload["test_union"]
            scores_a = score_in_context(model, context_a, std_pairs)
            scores_b = score_in_context(model, context_b, std_pairs)
            agree = score_agreement(scores_a, scores_b)
            auc_a, ap_a, _, _ = safe_auc_ap(std_labels, scores_a)
            auc_b, ap_b, _, _ = safe_auc_ap(std_labels, scores_b)
            top_a, k = topk_indices(scores_a, std_pairs[:, 0], std_pairs[:, 1], 100)
            top_b, _ = topk_indices(scores_b, std_pairs[:, 0], std_pairs[:, 1], 100)
            chunked = two_pass_chunked_scores(model, context_b, chunk_size=4096)
            full = model.predict(context_b, batch_size=0)
            two_pass = score_agreement(full, chunked)
            ref_aucs = []
            for rep in (0, 1, 2):
                ref = payload[f"ref_{rep}"]
                ref_scores = reference_context_scores(model, ref, std_pairs)
                auc, ap, _, _ = safe_auc_ap(std_labels, ref_scores)
                ref_aucs.append(auc)
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "comparison": f"reference_{rep}_vs_context_b",
                        "auc_left": auc,
                        "auc_right": auc_b,
                        "ap_left": ap,
                        "ap_right": ap_b,
                        **score_agreement(ref_scores, scores_b),
                    }
                )
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "comparison": "context_a_vs_b_standard",
                    "auc_left": auc_a,
                    "auc_right": auc_b,
                    "ap_left": ap_a,
                    "ap_right": ap_b,
                    "topk_overlap": len(set(top_a.tolist()) & set(top_b.tolist())) / max(1, k),
                    **agree,
                }
            )
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "comparison": "two_pass_vs_full_context_b",
                    "auc_left": np.nan,
                    "auc_right": np.nan,
                    "ap_left": np.nan,
                    "ap_right": np.nan,
                    **two_pass,
                    "reference_auc_std": float(np.std(ref_aucs, ddof=1)) if len(ref_aucs) > 1 else np.nan,
                    "n_context_b": int(len(context_b)),
                }
            )
            score_rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "n_context_a": int(len(context_a)),
                    "n_context_b": int(len(context_b)),
                    "standard_auc_context_a": auc_a,
                    "standard_auc_context_b": auc_b,
                }
            )
            print(f"[context] {dataset} seed={seed} A={auc_a:.4f} B={auc_b:.4f} two_pass_maxdiff={two_pass['max_abs_diff']:.3e}", flush=True)
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "ocn_context"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "ocn_context_sensitivity.csv", index=False)
    pd.DataFrame(score_rows).to_csv(out / "ocn_context_auc.csv", index=False)
    return frame
