"""A7: recompute AUC decomposition, CN/community, fusion, paired stats, missingness notes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (
    AUDIT,
    DATASETS,
    MAIN_MODELS,
    ORIGINAL_SEEDS,
    PHASE3,
    SEEDS,
    SETTINGS,
    ensure_dir,
    load_prediction,
    mean_std,
    safe_auc_ap,
    write_csv,
    write_json,
)


OUT = AUDIT / "math_stats"
CN_GROUPS = ("CN=0", "CN=1-2", "CN>=3")
DECOMP_MODELS = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
MIN_POS = 10
MIN_NEG = 10


def _group_auc(pos_scores, neg_scores):
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan
    labels = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    return float(roc_auc_score(labels, scores))


def decompose(labels, scores, groups) -> dict:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    pos_n = int((labels == 1).sum())
    neg_n = int((labels == 0).sum())
    cells = []
    recon = 0.0
    weight_sum = 0.0
    within_w = 0.0
    between_w = 0.0
    within_contrib = 0.0
    between_contrib = 0.0
    for i in CN_GROUPS:
        pos_mask = (labels == 1) & (groups == i)
        n_pos = int(pos_mask.sum())
        for j in CN_GROUPS:
            neg_mask = (labels == 0) & (groups == j)
            n_neg = int(neg_mask.sum())
            weight = (n_pos / pos_n) * (n_neg / neg_n) if pos_n and neg_n else 0.0
            auc = _group_auc(scores[pos_mask], scores[neg_mask])
            contrib = weight * (auc - 0.5) if np.isfinite(auc) else 0.0
            weighted = weight * auc if np.isfinite(auc) else 0.0
            cells.append(
                {
                    "pos_group": i,
                    "neg_group": j,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "weight": weight,
                    "auc": auc,
                    "same_group": i == j,
                    "excess_contribution": contrib,
                }
            )
            weight_sum += weight
            if np.isfinite(auc):
                recon += weighted
            if i == j:
                within_w += weight
                within_contrib += contrib
            else:
                between_w += weight
                between_contrib += contrib
    direct = float(roc_auc_score(labels, scores)) if pos_n and neg_n else np.nan
    return {
        "cells": cells,
        "direct_auc": direct,
        "reconstructed_auc": recon,
        "abs_error": abs(direct - recon) if np.isfinite(direct) else np.nan,
        "weight_sum": weight_sum,
        "within_weight": within_w,
        "between_weight": between_w,
        "within_excess": within_contrib,
        "between_excess": between_contrib,
        "note": "cell weight = (n_pos_i / n_pos) * (n_neg_j / n_neg); between-group weight is not the between-group edge-count ratio",
    }


def cn_group_metrics(frame, model) -> list[dict]:
    rows = []
    for group in CN_GROUPS:
        sub = frame[frame["cn_group"] == group]
        n_pos = int((sub["label"] == 1).sum())
        n_neg = int((sub["label"] == 0).sum())
        if n_pos < MIN_POS or n_neg < MIN_NEG:
            auc, ap = np.nan, np.nan
            status = "NA_insufficient_n"
        else:
            auc, ap, _, _ = safe_auc_ap(sub["label"], sub[model])
            status = "ok"
        rows.append({"cn_group": group, "model": model, "auc": auc, "ap": ap, "n_pos": n_pos, "n_neg": n_neg, "status": status})
    return rows


def cn_community_metrics(frame, model) -> list[dict]:
    rows = []
    for cn in CN_GROUPS:
        for comm in ("intra", "inter"):
            sub = frame[(frame["cn_group"] == cn) & (frame["community_group"] == comm)]
            n_pos = int((sub["label"] == 1).sum())
            n_neg = int((sub["label"] == 0).sum())
            if n_pos < MIN_POS or n_neg < MIN_NEG:
                auc, ap = np.nan, np.nan
                status = "NA_insufficient_n"
            else:
                auc, ap, _, _ = safe_auc_ap(sub["label"], sub[model])
                status = "ok"
            rows.append(
                {
                    "cn_group": cn,
                    "community_group": comm,
                    "model": model,
                    "auc": auc,
                    "ap": ap,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "status": status,
                }
            )
    return rows


def fusion_from_summary() -> dict:
    metrics_path = PHASE3 / "feature_fusion" / "feature_fusion_metrics.csv"
    gain_path = PHASE3 / "feature_fusion" / "embedding_incremental_gain.csv"
    out = {"per_candidate_predictions_exist": False}
    if gain_path.exists():
        gain = pd.read_csv(gain_path)
        write_csv(OUT / "fusion_gain_source.csv", gain)
        rows = []
        for keys, grp in gain.groupby(["dataset", "setting", "embedding"]):
            m, s = mean_std(grp["delta_embedding_given_struct"])
            rows.append(
                {
                    "dataset": keys[0],
                    "setting": keys[1],
                    "embedding": keys[2],
                    "delta_mean": m,
                    "delta_std": s,
                    "n_seeds": int(grp["split_seed"].nunique()),
                    "verification": "summary_csv_only",
                }
            )
        write_csv(OUT / "fusion_gain_means.csv", pd.DataFrame(rows))
        out["n_gain_rows"] = int(len(gain))
        fb = gain[(gain["dataset"] == "Facebook") & (gain["setting"] == "standard") & (gain["embedding"] == "node2vec")]
        lf = gain[(gain["dataset"] == "LastFM") & (gain["setting"] == "standard") & (gain["embedding"] == "node2vec")]
        out["facebook_standard_node2vec_delta_mean"] = float(fb["delta_embedding_given_struct"].mean()) if len(fb) else np.nan
        out["lastfm_standard_node2vec_delta_mean"] = float(lf["delta_embedding_given_struct"].mean()) if len(lf) else np.nan
    if metrics_path.exists():
        write_csv(OUT / "fusion_metrics_source.csv", pd.read_csv(metrics_path))
    return out


def missingness_audit() -> dict:
    path = PHASE3 / "robustness" / "missingness_absolute_and_drop.csv"
    rescore = PHASE3 / "robustness" / "missingness_ocn_context_b_rescore.csv"
    payload = {"per_candidate_predictions_exist": False}
    if path.exists():
        frame = pd.read_csv(path)
        write_csv(OUT / "missingness_source.csv", frame)
        payload["protocol_notes"] = sorted(frame["protocol_note"].dropna().unique().tolist()) if "protocol_note" in frame else []
        payload["n_rows"] = int(len(frame))
        payload["mixed_protocol_rows"] = int((frame["protocol_note"] != "phase2_protocol_v3_auxiliary").sum()) if "protocol_note" in frame else None
    if rescore.exists():
        write_csv(OUT / "missingness_ocn_context_b_rescore_source.csv", pd.read_csv(rescore))
        payload["ocn_context_b_rescore_exists"] = True
    else:
        payload["ocn_context_b_rescore_exists"] = False
    payload["status"] = "auxiliary_only_unless_protocol_matched"
    return payload


def main() -> None:
    ensure_dir(OUT)
    decomp_rows = []
    cell_rows = []
    cn_rows = []
    comm_rows = []
    paired_rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            std = load_prediction(dataset, seed, "standard")
            dc = load_prediction(dataset, seed, "degree_corrected")
            dm = load_prediction(dataset, seed, "degree_matched")
            n2v = {
                "standard": float(safe_auc_ap(std["label"], std["node2vec"])[0]),
                "degree_corrected": float(safe_auc_ap(dc["label"], dc["node2vec"])[0]),
                "degree_matched": float(safe_auc_ap(dm["label"], dm["node2vec"])[0]),
            }
            slr = {
                "standard": float(safe_auc_ap(std["label"], std["Struct-LR"])[0]),
                "degree_corrected": float(safe_auc_ap(dc["label"], dc["Struct-LR"])[0]),
                "degree_matched": float(safe_auc_ap(dm["label"], dm["Struct-LR"])[0]),
            }
            paired_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "node2vec_standard": n2v["standard"],
                    "struct_lr_standard": slr["standard"],
                    "node2vec_minus_struct_standard": n2v["standard"] - slr["standard"],
                    "node2vec_dc": n2v["degree_corrected"],
                    "struct_lr_dc": slr["degree_corrected"],
                    "node2vec_dm": n2v["degree_matched"],
                    "struct_lr_dm": slr["degree_matched"],
                    "node2vec_gt_struct_standard": n2v["standard"] > slr["standard"],
                    "node2vec_gt_struct_dc": n2v["degree_corrected"] > slr["degree_corrected"],
                    "node2vec_gt_struct_dm": n2v["degree_matched"] > slr["degree_matched"],
                }
            )
            for setting in SETTINGS:
                frame = load_prediction(dataset, seed, setting)
                for model in DECOMP_MODELS:
                    result = decompose(frame["label"].to_numpy(), frame[model].to_numpy(), frame["cn_group"].to_numpy())
                    decomp_rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "setting": setting,
                            "model": model,
                            **{k: v for k, v in result.items() if k != "cells"},
                        }
                    )
                    for cell in result["cells"]:
                        cell_rows.append({"dataset": dataset, "seed": seed, "setting": setting, "model": model, **cell})
                for model in MAIN_MODELS:
                    for row in cn_group_metrics(frame, model):
                        cn_rows.append({"dataset": dataset, "seed": seed, "setting": setting, **row})
                    for row in cn_community_metrics(frame, model):
                        comm_rows.append({"dataset": dataset, "seed": seed, "setting": setting, **row})
            print(f"math {dataset} seed {seed}")

    decomp = pd.DataFrame(decomp_rows)
    write_csv(OUT / "auc_decomposition_summary.csv", decomp)
    write_csv(OUT / "auc_decomposition_cells.csv", pd.DataFrame(cell_rows))
    write_csv(OUT / "cn_group_metrics.csv", pd.DataFrame(cn_rows))
    write_csv(OUT / "cn_community_metrics.csv", pd.DataFrame(comm_rows))
    paired = pd.DataFrame(paired_rows)
    write_csv(OUT / "paired_node2vec_struct.csv", paired)

    # five-seed means for decomposition claims
    claim_rows = []
    five = decomp[decomp["seed"].isin(SEEDS)]
    for dataset, setting, model in (
        ("Facebook", "standard", "CN"),
        ("LastFM", "standard", "CN"),
        ("Facebook", "hard_cn", "CN"),
        ("LastFM", "standard", "node2vec"),
    ):
        sub = five[(five["dataset"] == dataset) & (five["setting"] == setting) & (five["model"] == model)]
        claim_rows.append(
            {
                "dataset": dataset,
                "setting": setting,
                "model": model,
                "within_weight_mean": float(sub["within_weight"].mean()),
                "between_weight_mean": float(sub["between_weight"].mean()),
                "within_excess_mean": float(sub["within_excess"].mean()),
                "between_excess_mean": float(sub["between_excess"].mean()),
                "max_abs_recon_error": float(sub["abs_error"].max()),
                "weight_sum_mean": float(sub["weight_sum"].mean()),
            }
        )
    write_csv(OUT / "decomposition_claim_check.csv", pd.DataFrame(claim_rows))

    lastfm = paired[paired["dataset"] == "LastFM"]
    payload = {
        "max_decomp_abs_error": float(decomp["abs_error"].max()),
        "all_weight_sums_close_to_1": bool(np.allclose(decomp["weight_sum"], 1.0, atol=1e-12)),
        "lastfm_node2vec_gt_struct_all_5_standard": bool(lastfm["node2vec_gt_struct_standard"].all()),
        "lastfm_node2vec_minus_struct_standard_mean": float(lastfm["node2vec_minus_struct_standard"].mean()),
        "facebook_standard_cn_between_weight_mean": float(
            decomp[(decomp.dataset == "Facebook") & (decomp.setting == "standard") & (decomp.model == "CN")][
                "between_weight"
            ].mean()
        ),
        "lastfm_standard_cn_between_weight_mean": float(
            decomp[(decomp.dataset == "LastFM") & (decomp.setting == "standard") & (decomp.model == "CN")][
                "between_weight"
            ].mean()
        ),
        "facebook_hard_cn_within_weight_mean": float(
            decomp[(decomp.dataset == "Facebook") & (decomp.setting == "hard_cn") & (decomp.model == "CN")][
                "within_weight"
            ].mean()
        ),
        "fusion": fusion_from_summary(),
        "missingness": missingness_audit(),
        "three_seed_ablation_not_mixed_with_five_seed_main": True,
    }
    write_json(OUT / "math_stats_summary.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
