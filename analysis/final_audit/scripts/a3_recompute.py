"""A3: independently recompute metrics from raw prediction files."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    AUDIT,
    AUC_TOL,
    DATASETS,
    MAIN_MODELS,
    ORIGINAL_SEEDS,
    PHASE1,
    PHASE2,
    PHASE3,
    SEEDS,
    SETTINGS,
    SUMMARY_TOL,
    TOPK,
    candidate_dir,
    ensure_dir,
    load_prediction,
    mean_std,
    n_nodes_of,
    pair_keys,
    prediction_path,
    safe_auc_ap,
    topk_indices,
    write_csv,
    write_json,
)
from lp_analysis.data import split_edges
from lp_phase2.data import load_dataset


OUT = AUDIT / "numerical_verification"


def _integrity(frame: pd.DataFrame, dataset: str, seed: int, setting: str, n_nodes: int, expected_pos: set[int]) -> dict:
    issues = []
    required = ["source", "target", "label", "checkpoint_id", "context_id", "candidate_set_id"] + MAIN_MODELS
    missing_cols = [c for c in required if c not in frame.columns]
    if missing_cols:
        issues.append("missing_columns:" + ",".join(missing_cols))
    keys = pair_keys(frame[["source", "target"]].to_numpy(), n_nodes) if {"source", "target"} <= set(frame.columns) else np.array([])
    n_dup = int(len(keys) - len(set(map(int, keys)))) if len(keys) else 0
    n_self = int((frame["source"] == frame["target"]).sum()) if "source" in frame else 0
    n_nonfinite = 0
    for model in MAIN_MODELS:
        if model in frame.columns:
            n_nonfinite += int((~np.isfinite(frame[model].to_numpy(dtype=float))).sum())
    pos = frame.loc[frame["label"] == 1, ["source", "target"]].to_numpy() if "label" in frame else np.zeros((0, 2))
    pos_keys = set(map(int, pair_keys(pos, n_nodes))) if len(pos) else set()
    labels_ok = set(frame["label"].unique()) <= {0, 1} if "label" in frame else False
    context_ok = bool((frame["context_id"] == "context_b").all()) if "context_id" in frame else False
    if n_dup:
        issues.append(f"duplicate_pairs:{n_dup}")
    if n_self:
        issues.append(f"self_loops:{n_self}")
    if n_nonfinite:
        issues.append(f"nonfinite_scores:{n_nonfinite}")
    if not labels_ok:
        issues.append("bad_labels")
    if not context_ok:
        issues.append("context_id_not_all_context_b")
    if setting != "degree_matched" and pos_keys != expected_pos:
        issues.append("positive_set_mismatch_vs_split")
    return {
        "dataset": dataset,
        "seed": seed,
        "setting": setting,
        "n_rows": int(len(frame)),
        "n_pos": int((frame["label"] == 1).sum()) if "label" in frame else 0,
        "n_neg": int((frame["label"] == 0).sum()) if "label" in frame else 0,
        "n_duplicate_pairs": n_dup,
        "n_self_loops": n_self,
        "n_nonfinite_scores": n_nonfinite,
        "labels_ok": labels_ok,
        "context_ok": context_ok,
        "positives_match_expected": pos_keys == expected_pos if setting != "degree_matched" else True,
        "checkpoint_id_unique": int(frame["checkpoint_id"].nunique()) if "checkpoint_id" in frame else 0,
        "candidate_set_id": str(frame["candidate_set_id"].iloc[0]) if "candidate_set_id" in frame and len(frame) else "",
        "issues": ";".join(issues),
        "ok": len(issues) == 0,
    }


def _metrics_for_frame(frame, dataset, seed, setting, models) -> list[dict]:
    rows = []
    labels = frame["label"].to_numpy()
    sources = frame["source"].to_numpy()
    targets = frame["target"].to_numpy()
    pos_mask = labels == 1
    n_pos = int(pos_mask.sum())
    for model in models:
        if model not in frame.columns:
            continue
        scores = frame[model].to_numpy(dtype=float)
        auc, ap, _, _ = safe_auc_ap(labels, scores)
        row = {
            "dataset": dataset,
            "seed": seed,
            "setting": setting,
            "model": model,
            "auc": auc,
            "ap": ap,
            "n_pos": n_pos,
            "n_neg": int((labels == 0).sum()),
        }
        correct_sets = {}
        for k in TOPK:
            idx, k_used = topk_indices(scores, sources, targets, k)
            top_labels = labels[idx]
            n_correct = int(top_labels.sum())
            row[f"precision@{k}"] = n_correct / k_used if k_used else np.nan
            row[f"recall@{k}"] = n_correct / n_pos if n_pos else np.nan
            row[f"k_used@{k}"] = k_used
            correct_sets[k] = set(
                zip(sources[idx][top_labels == 1].tolist(), targets[idx][top_labels == 1].tolist())
            )
            row[f"_correct@{k}"] = correct_sets[k]
            row[f"_topk@{k}"] = set(zip(sources[idx].tolist(), targets[idx].tolist()))
        rows.append(row)
    return rows


def _overlap_rows(metric_rows: list[dict]) -> list[dict]:
    by_key = {}
    for row in metric_rows:
        by_key.setdefault((row["dataset"], row["seed"], row["setting"]), []).append(row)
    out = []
    for (dataset, seed, setting), rows in by_key.items():
        for i, left in enumerate(rows):
            for right in rows[i + 1 :]:
                for k in TOPK:
                    a = left[f"_topk@{k}"]
                    b = right[f"_topk@{k}"]
                    ca = left[f"_correct@{k}"]
                    cb = right[f"_correct@{k}"]
                    union_c = ca | cb
                    out.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "setting": setting,
                            "model_a": left["model"],
                            "model_b": right["model"],
                            "k": k,
                            "topk_overlap": (len(a & b) / k) if k else np.nan,
                            "correct_jaccard": (len(ca & cb) / len(union_c)) if union_c else np.nan,
                            "unique_correct_a": len(ca - cb),
                            "unique_correct_b": len(cb - ca),
                        }
                    )
    return out


def _strip_private(rows: list[dict]) -> pd.DataFrame:
    clean = []
    for row in rows:
        clean.append({k: v for k, v in row.items() if not str(k).startswith("_")})
    return pd.DataFrame(clean)


def historical_recompute() -> pd.DataFrame:
    rows = []
    for seed in ORIGINAL_SEEDS:
        for setting in ("standard", "degree_corrected"):
            path = PHASE1 / "predictions" / f"{setting}_wide_seed_{seed}.csv.gz"
            if path.exists():
                frame = pd.read_csv(path)
                models = [c for c in MAIN_MODELS if c in frame.columns]
                if "label" in frame.columns:
                    for model in models:
                        auc, ap, n_pos, n_neg = safe_auc_ap(frame["label"], frame[model])
                        rows.append(
                            {
                                "round": "phase1_v2",
                                "dataset": "Facebook",
                                "seed": seed,
                                "setting": setting,
                                "model": model,
                                "auc": auc,
                                "ap": ap,
                                "n_pos": n_pos,
                                "n_neg": n_neg,
                                "path": str(path),
                            }
                        )
            for dataset in DATASETS:
                path = PHASE2 / "predictions" / dataset / f"{setting}_wide_seed_{seed}.csv.gz"
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                models = [c for c in MAIN_MODELS if c in frame.columns]
                if "label" not in frame.columns:
                    continue
                for model in models:
                    auc, ap, n_pos, n_neg = safe_auc_ap(frame["label"], frame[model])
                    rows.append(
                        {
                            "round": "phase2",
                            "dataset": dataset,
                            "seed": seed,
                            "setting": setting,
                            "model": model,
                            "auc": auc,
                            "ap": ap,
                            "n_pos": n_pos,
                            "n_neg": n_neg,
                            "path": str(path),
                        }
                    )
    return pd.DataFrame(rows)


def compare_to_historical_tables(recomputed: pd.DataFrame) -> pd.DataFrame:
    protocol = PHASE3 / "tables" / "all_final_protocol_metrics.csv"
    if not protocol.exists():
        protocol = PHASE3 / "tables" / "final_protocol_metrics_original_seeds.csv"
    hist = pd.read_csv(protocol)
    # keep main settings only
    hist = hist[hist["setting"].isin(SETTINGS)].copy()
    merged = recomputed.merge(
        hist,
        left_on=["dataset", "seed", "setting", "model"],
        right_on=["dataset", "split_seed", "setting", "model"],
        how="left",
        suffixes=("_re", "_hist"),
    )
    rows = []
    for rec in merged.itertuples(index=False):
        auc_hist = getattr(rec, "auc_hist", np.nan) if hasattr(rec, "auc_hist") else getattr(rec, "auc", np.nan)
        # after merge, recomputed auc is auc_re if hist also has auc
        auc_re = rec.auc_re if hasattr(rec, "auc_re") else rec.auc
        ap_re = rec.ap_re if hasattr(rec, "ap_re") else rec.ap
        auc_h = rec.auc_hist if hasattr(rec, "auc_hist") else np.nan
        ap_h = rec.ap_hist if hasattr(rec, "ap_hist") else np.nan
        rows.append(
            {
                "dataset": rec.dataset,
                "seed": rec.seed,
                "setting": rec.setting,
                "model": rec.model,
                "auc_recomputed": auc_re,
                "auc_historical_table": auc_h,
                "auc_abs_diff": abs(auc_re - auc_h) if np.isfinite(auc_h) else np.nan,
                "ap_recomputed": ap_re,
                "ap_historical_table": ap_h,
                "ap_abs_diff": abs(ap_re - ap_h) if np.isfinite(ap_h) else np.nan,
                "auc_match_1e-10": bool(np.isfinite(auc_h) and abs(auc_re - auc_h) <= AUC_TOL),
                "ap_match_1e-10": bool(np.isfinite(ap_h) and abs(ap_re - ap_h) <= AUC_TOL),
            }
        )
    return pd.DataFrame(rows)


def findings_claim_table(summary: pd.DataFrame) -> pd.DataFrame:
    claims = [
        ("Facebook", "Struct-LR", "standard", 0.9922),
        ("Facebook", "Struct-LR", "degree_corrected", 0.9766),
        ("Facebook", "Struct-LR", "degree_matched", 0.9641),
        ("Facebook", "GAE+Struct", "standard", 0.9912),
        ("Facebook", "GAE+Struct", "degree_corrected", 0.9783),
        ("Facebook", "GAE+Struct", "degree_matched", 0.9668),
        ("Facebook", "OCN", "standard", 0.9900),
        ("Facebook", "OCN", "degree_corrected", 0.9829),
        ("Facebook", "OCN", "degree_matched", 0.9742),
        ("Facebook", "node2vec", "standard", 0.9834),
        ("Facebook", "node2vec", "degree_corrected", 0.9755),
        ("Facebook", "node2vec", "degree_matched", 0.9668),
        ("LastFM", "node2vec", "standard", 0.9042),
        ("LastFM", "node2vec", "degree_corrected", 0.9047),
        ("LastFM", "node2vec", "degree_matched", 0.9032),
        ("LastFM", "Katz", "standard", 0.8850),
        ("LastFM", "Katz", "degree_corrected", 0.8251),
        ("LastFM", "Katz", "degree_matched", 0.8335),
        ("LastFM", "OCN", "standard", 0.8600),
        ("LastFM", "OCN", "degree_corrected", 0.8255),
        ("LastFM", "OCN", "degree_matched", 0.8298),
        ("LastFM", "Struct-LR", "standard", 0.8591),
        ("LastFM", "Struct-LR", "degree_corrected", 0.8260),
        ("LastFM", "Struct-LR", "degree_matched", 0.8307),
        ("LastFM", "Refined-GAE-adapted", "standard", 0.8153),
        ("LastFM", "Refined-GAE-adapted", "degree_corrected", 0.4700),
        ("LastFM", "Refined-GAE-adapted", "degree_matched", 0.4973),
        ("LastFM", "GAE-dot", "standard", 0.7607),
        ("LastFM", "GAE-dot", "degree_corrected", 0.5016),
        ("LastFM", "GAE-dot", "degree_matched", 0.5260),
        ("Facebook", "PA", "degree_matched", 0.5000),
        ("LastFM", "PA", "degree_matched", 0.5000),
        ("Facebook", "PA", "standard", 0.8305),
        ("LastFM", "PA", "standard", 0.7905),
    ]
    rows = []
    five = summary[summary["seed_set"] == "all_5"]
    for dataset, model, setting, claimed in claims:
        hit = five[(five["dataset"] == dataset) & (five["model"] == model) & (five["setting"] == setting)]
        recomputed = float(hit["auc_mean"].iloc[0]) if len(hit) else np.nan
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "setting": setting,
                "findings_claimed_4dp": claimed,
                "recomputed_mean": recomputed,
                "recomputed_4dp": None if not np.isfinite(recomputed) else round(recomputed + 1e-15, 4),
                "match_after_rounding": bool(np.isfinite(recomputed) and round(recomputed + 1e-15, 4) == claimed),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dir(OUT)
    integrity_rows = []
    metric_rows = []
    datasets = {name: load_dataset(name) for name in DATASETS}
    for dataset in DATASETS:
        data = datasets[dataset]
        n_nodes = data["n_nodes"]
        for seed in SEEDS:
            split = split_edges(n_nodes, data["edges"], seed)
            expected_pos = set(map(int, pair_keys(split.test_pos, n_nodes)))
            frozen = np.load(candidate_dir(dataset, seed) / "candidates.npz")
            dm_pos = set(map(int, pair_keys(frozen["dm_pos"], n_nodes)))
            for setting in SETTINGS:
                path = prediction_path(dataset, seed, setting)
                frame = load_prediction(dataset, seed, setting)
                expected = dm_pos if setting == "degree_matched" else expected_pos
                integrity_rows.append(_integrity(frame, dataset, seed, setting, n_nodes, expected))
                metric_rows.extend(_metrics_for_frame(frame, dataset, seed, setting, MAIN_MODELS))
            print(f"recomputed {dataset} seed {seed}")

    integrity = pd.DataFrame(integrity_rows)
    metrics = _strip_private(metric_rows)
    write_csv(OUT / "prediction_integrity.csv", integrity)
    write_csv(OUT / "recomputed_metrics.csv", metrics)
    write_csv(OUT / "topk_overlap.csv", pd.DataFrame(_overlap_rows(metric_rows)))

    summary_rows = []
    for seed_set, seeds in (("original_3", ORIGINAL_SEEDS), ("all_5", SEEDS)):
        sub = metrics[metrics["seed"].isin(seeds)]
        for (dataset, setting, model), grp in sub.groupby(["dataset", "setting", "model"]):
            auc_m, auc_s = mean_std(grp["auc"])
            ap_m, ap_s = mean_std(grp["ap"])
            summary_rows.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "model": model,
                    "seed_set": seed_set,
                    "n_seeds": int(grp["seed"].nunique()),
                    "auc_mean": auc_m,
                    "auc_std": auc_s,
                    "ap_mean": ap_m,
                    "ap_std": ap_s,
                    "precision@100_mean": float(grp["precision@100"].mean()),
                    "recall@100_mean": float(grp["recall@100"].mean()),
                }
            )
    summary = pd.DataFrame(summary_rows)
    write_csv(OUT / "recomputed_main_summary.csv", summary)

    comparison = compare_to_historical_tables(metrics)
    write_csv(OUT / "comparison_vs_phase3_tables.csv", comparison)
    claims = findings_claim_table(summary)
    write_csv(OUT / "findings_claim_check.csv", claims)
    hist = historical_recompute()
    write_csv(OUT / "historical_phase1_phase2_recompute.csv", hist)

    n_cmp = int(comparison["auc_historical_table"].notna().sum())
    summary_json = {
        "n_prediction_files": int(len(integrity)),
        "all_prediction_integrity_ok": bool(integrity["ok"].all()),
        "n_metric_rows": int(len(metrics)),
        "n_compared_to_phase3_table": n_cmp,
        "auc_table_match_rate": float(comparison["auc_match_1e-10"].mean()) if n_cmp else np.nan,
        "ap_table_match_rate": float(comparison["ap_match_1e-10"].mean()) if n_cmp else np.nan,
        "max_auc_table_diff": float(comparison["auc_abs_diff"].max()) if n_cmp else np.nan,
        "findings_claim_match_rate": float(claims["match_after_rounding"].mean()),
        "n_findings_claims_checked": int(len(claims)),
        "n_findings_claims_matched": int(claims["match_after_rounding"].sum()),
    }
    write_json(OUT / "numerical_verification_summary.json", summary_json)
    print(summary_json)


if __name__ == "__main__":
    main()
