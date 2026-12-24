"""Top-K structural profiles, CN x community tables, and missingness consistency notes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lp_analysis.metrics import safe_auc_ap, topk_indices

from .config import MIN_GROUP_NEG, MIN_GROUP_POS, ORIGINAL_SEEDS, PHASE3_ROOT

PROFILE_MODELS = ["RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]


def _symmetric_profile(frame: pd.DataFrame, degrees: np.ndarray, idx: np.ndarray) -> dict:
    sub = frame.iloc[idx]
    du = degrees[sub["source"].to_numpy()]
    dv = degrees[sub["target"].to_numpy()]
    dmin = np.minimum(du, dv)
    dmax = np.maximum(du, dv)
    return {
        "mean_degree": float(((du + dv) / 2).mean()),
        "min_degree": float(dmin.mean()),
        "max_degree": float(dmax.mean()),
        "degree_product": float((du * dv).mean()),
        "degree_ratio": float(np.divide(dmax, np.maximum(dmin, 1)).mean()),
        "isolate_endpoint_rate": float(((du == 0) | (dv == 0)).mean()),
        "precision": float(sub["label"].mean()),
    }


def topk_profiles(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS, k_values=(100, 500, 1000)):
    rows = []
    overlap_rows = []
    for dataset in datasets:
        for seed in seeds:
            pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
            degrees = np.load(
                PHASE3_ROOT / "negative_sampling" / "candidates" / dataset / f"seed_{seed}" / "candidates.npz"
            )["degrees"]
            for setting in ("standard", "degree_matched", "hard_cn", "hard_path"):
                path = pred_dir / f"{setting}_context_b.csv.gz"
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                tops = {}
                correct = {}
                for model in PROFILE_MODELS:
                    for k in k_values:
                        idx, k_used = topk_indices(frame[model], frame["source"], frame["target"], k)
                        tops[(model, k)] = set(idx.tolist())
                        correct[(model, k)] = set(idx[frame.iloc[idx]["label"].to_numpy() == 1].tolist())
                        profile = _symmetric_profile(frame, degrees, idx)
                        rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "setting": setting,
                                "model": model,
                                "k": k_used,
                                **profile,
                                "recall": float(frame.iloc[idx]["label"].sum() / max(1, frame["label"].sum())),
                            }
                        )
                for k in k_values:
                    models = PROFILE_MODELS
                    for i, left in enumerate(models):
                        for right in models[i + 1 :]:
                            a = correct[(left, k)]
                            b = correct[(right, k)]
                            union = len(a | b)
                            overlap_rows.append(
                                {
                                    "dataset": dataset,
                                    "split_seed": seed,
                                    "setting": setting,
                                    "k": k,
                                    "model_a": left,
                                    "model_b": right,
                                    "prediction_overlap": len(tops[(left, k)] & tops[(right, k)]) / max(1, k),
                                    "correct_jaccard": (len(a & b) / union) if union else np.nan,
                                    "unique_correct_a": len(a - b),
                                    "unique_correct_b": len(b - a),
                                }
                            )
    profiles = pd.DataFrame(rows)
    overlap = pd.DataFrame(overlap_rows)
    out = PHASE3_ROOT / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(out / "topk_structure_profiles.csv", index=False)
    overlap.to_csv(out / "topk_overlap.csv", index=False)
    return profiles, overlap


def cn_community_tables(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS):
    rows = []
    models = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    for dataset in datasets:
        for seed in seeds:
            pred_dir = PHASE3_ROOT / "predictions" / dataset / f"seed_{seed}"
            for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                path = pred_dir / f"{setting}_context_b.csv.gz"
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                for model in models:
                    for cn_group in ("CN=0", "CN=1-2", "CN>=3"):
                        for comm in ("intra", "inter"):
                            mask = (frame["cn_group"] == cn_group) & (frame["community_group"] == comm)
                            sub = frame[mask]
                            auc, ap, n_pos, n_neg = safe_auc_ap(sub["label"], sub[model])
                            if n_pos < MIN_GROUP_POS or n_neg < MIN_GROUP_NEG:
                                auc, ap = np.nan, np.nan
                            rows.append(
                                {
                                    "dataset": dataset,
                                    "split_seed": seed,
                                    "setting": setting,
                                    "model": model,
                                    "cn_group": cn_group,
                                    "community_group": comm,
                                    "n_pos": n_pos,
                                    "n_neg": n_neg,
                                    "pos_rate": float(n_pos / max(1, n_pos + n_neg)),
                                    "auc": auc,
                                    "ap": ap,
                                }
                            )
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "robustness"
    frame.to_csv(out / "cn_community_results.csv", index=False)
    return frame
