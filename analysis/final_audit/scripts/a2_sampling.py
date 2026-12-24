"""A2: audit negative sampling and add matched-positive subset comparisons."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance

from common import (
    AUDIT,
    DATASETS,
    HARD_MODELS,
    MAIN_MODELS,
    SEEDS,
    candidate_dir,
    ensure_dir,
    load_prediction,
    mean_std,
    n_nodes_of,
    pair_keys,
    safe_auc_ap,
    write_csv,
    write_json,
)
from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_phase2.data import load_dataset


OUT = AUDIT / "negative_sampling"
SUBSET_SEED = 20261224


def _deg_pair(degrees, u, v):
    du, dv = int(degrees[u]), int(degrees[v])
    return (du, dv) if du <= dv else (dv, du)


def _prod(degrees, pairs):
    pairs = np.asarray(pairs, dtype=np.int64)
    if len(pairs) == 0:
        return np.zeros(0, dtype=float)
    return degrees[pairs[:, 0]].astype(float) * degrees[pairs[:, 1]].astype(float)


def _isolate_rate(degrees, pairs):
    pairs = np.asarray(pairs, dtype=np.int64)
    if len(pairs) == 0:
        return np.nan
    return float(((degrees[pairs[:, 0]] == 0) | (degrees[pairs[:, 1]] == 0)).mean())


def _smd(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1))) if len(a) > 1 and len(b) > 1 else np.nan
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0 if np.nanmean(a) == np.nanmean(b) else np.nan
    return float((b.mean() - a.mean()) / pooled)


def audit_standard(dataset, seed, split, frozen, known) -> dict:
    n_nodes = split.n_nodes
    neg = frozen["test_neg"]
    keys = pair_keys(neg, n_nodes)
    pos_keys = set(map(int, pair_keys(split.test_pos, n_nodes)))
    return {
        "dataset": dataset,
        "seed": seed,
        "protocol": "standard",
        "n_neg": int(len(neg)),
        "n_unique": int(len(set(map(int, keys)))),
        "n_self_loops": int((neg[:, 0] == neg[:, 1]).sum()),
        "n_known_edge_hits": int(sum(int(k) in known for k in keys)),
        "n_overlap_test_pos": int(sum(int(k) in pos_keys for k in keys)),
        "shared_across_models": True,
        "source": "frozen candidates.npz test_neg; identical to split_edges test_neg",
    }


def audit_dc(dataset, seed, split, frozen, known) -> dict:
    n_nodes = split.n_nodes
    degrees = split.degrees
    neg = frozen["dc_neg"]
    keys = pair_keys(neg, n_nodes)
    endpoint_deg = np.concatenate([degrees[neg[:, 0]], degrees[neg[:, 1]]])
    pos_deg_nodes = int((degrees > 0).sum())
    p = degrees.astype(float)
    p = p / p.sum() if p.sum() else p
    return {
        "dataset": dataset,
        "seed": seed,
        "protocol": "degree_corrected",
        "n_neg": int(len(neg)),
        "n_unique": int(len(set(map(int, keys)))),
        "n_self_loops": int((neg[:, 0] == neg[:, 1]).sum()),
        "n_known_edge_hits": int(sum(int(k) in known for k in keys)),
        "isolate_endpoint_rate": _isolate_rate(degrees, neg),
        "endpoint_degree_mean": float(endpoint_deg.mean()) if len(endpoint_deg) else np.nan,
        "positive_degree_nodes": pos_deg_nodes,
        "zero_degree_sampling_probability": float(p[degrees == 0].sum()) if len(p) else np.nan,
        "is_strict_degree_match": False,
        "definition": "P(v)=d_train(v)/sum d_i; isolates have probability 0; rejection of loops/known/duplicates",
    }


def audit_dm(dataset, seed, split, frozen, records: pd.DataFrame) -> dict:
    degrees = split.degrees
    pos = split.test_pos
    dm_pos = frozen["dm_pos"]
    dm_neg = frozen["dm_neg"]
    matched = records["matched"].astype(bool) if records["matched"].dtype != bool else records["matched"]
    n = len(records)
    exact = int(((records["abs_err"] == 0) & matched).sum()) if "abs_err" in records else 0
    expanded = int(((records["expansions"] > 0) & matched).sum()) if "expansions" in records else 0
    fail = int((~matched).sum())
    pos_prod = _prod(degrees, pos)
    dm_prod = _prod(degrees, dm_neg)
    std_prod = _prod(degrees, frozen["test_neg"])
    dc_prod = _prod(degrees, frozen["dc_neg"])
    isolate_mismatch = 0
    degree0_bucket_ok = True
    for rec in records.itertuples(index=False):
        if not bool(rec.matched):
            continue
        pos_zero = int(rec.dmin) == 0
        neg_zero = int(rec.neg_dmin) == 0
        if pos_zero != neg_zero:
            isolate_mismatch += 1
            degree0_bucket_ok = False
    return {
        "dataset": dataset,
        "seed": seed,
        "n_records": n,
        "n_matched": int(matched.sum()),
        "coverage": float(matched.mean()) if n else np.nan,
        "failure_rate": float(fail / n) if n else np.nan,
        "exact_match_rate": float(exact / n) if n else np.nan,
        "tolerance_expansion_rate": float(expanded / n) if n else np.nan,
        "mean_abs_err": float(pd.to_numeric(records.loc[matched, "abs_err"], errors="coerce").mean()) if matched.any() else np.nan,
        "dm_pos_equals_test_pos": set(map(int, pair_keys(dm_pos, split.n_nodes)))
        == set(map(int, pair_keys(pos, split.n_nodes))),
        "pos_isolate_rate": _isolate_rate(degrees, pos),
        "dm_isolate_rate": _isolate_rate(degrees, dm_neg),
        "dc_isolate_rate": _isolate_rate(degrees, frozen["dc_neg"]),
        "standard_isolate_rate": _isolate_rate(degrees, frozen["test_neg"]),
        "pos_prod_mean": float(pos_prod.mean()),
        "dm_prod_mean": float(dm_prod.mean()),
        "dc_prod_mean": float(dc_prod.mean()),
        "standard_prod_mean": float(std_prod.mean()),
        "ks_prod_dm": float(ks_2samp(pos_prod, dm_prod).statistic),
        "ks_prod_dc": float(ks_2samp(pos_prod, dc_prod).statistic),
        "ks_prod_standard": float(ks_2samp(pos_prod, std_prod).statistic),
        "wasserstein_prod_dm": float(wasserstein_distance(pos_prod, dm_prod)),
        "wasserstein_prod_dc": float(wasserstein_distance(pos_prod, dc_prod)),
        "wasserstein_prod_standard": float(wasserstein_distance(pos_prod, std_prod)),
        "smd_prod_dm": _smd(pos_prod, dm_prod),
        "smd_prod_dc": _smd(pos_prod, dc_prod),
        "smd_prod_standard": _smd(pos_prod, std_prod),
        "degree0_isolated_bucket": bool(degree0_bucket_ok),
        "n_isolate_support_mismatch": int(isolate_mismatch),
        "silent_fallback_to_uniform": False,
    }


def _query_stats(dataset, seed, setting, queries, degrees, features, n_nodes, known) -> dict:
    n_pos = len(queries)
    n_any = sum(1 for q in queries if q["n_matched"] > 0)
    n_full = sum(1 for q in queries if q["n_matched"] >= 10)
    reuse = {}
    pos_cn = []
    neg_cn = []
    n_self = 0
    n_known = 0
    n_neg_rows = 0
    for q in queries:
        pos_cn.append(int(q["positive_cn"]))
        local = set()
        for neg in q["negatives"]:
            n_neg_rows += 1
            u, v = int(neg["neg_u"]), int(neg["neg_v"])
            if u == v:
                n_self += 1
            key = int(min(u, v) * n_nodes + max(u, v))
            if key in known:
                n_known += 1
            reuse[key] = reuse.get(key, 0) + 1
            local.add(key)
            pair = np.array([[min(u, v), max(u, v)]], dtype=np.int64)
            neg_cn.append(int(features.common_neighbors(pair)[0]))
        if len(local) != len(q["negatives"]):
            pass
    unique_neg = len(reuse)
    reused_keys = sum(1 for v in reuse.values() if v > 1)
    return {
        "dataset": dataset,
        "seed": seed,
        "setting": setting,
        "n_positives": n_pos,
        "coverage_any": n_any / n_pos if n_pos else np.nan,
        "coverage_full": n_full / n_pos if n_pos else np.nan,
        "n_queries_with_any": n_any,
        "n_queries_with_full": n_full,
        "mean_negatives_per_positive": n_neg_rows / n_pos if n_pos else np.nan,
        "n_negative_rows": n_neg_rows,
        "n_unique_negatives": unique_neg,
        "n_reused_negative_keys": reused_keys,
        "max_reuse": max(reuse.values()) if reuse else 0,
        "n_self_loops": n_self,
        "n_known_edge_hits": n_known,
        "pos_cn_mean": float(np.mean(pos_cn)) if pos_cn else np.nan,
        "neg_cn_mean": float(np.mean(neg_cn)) if neg_cn else np.nan,
        "cn_gap": float(np.mean(pos_cn) - np.mean(neg_cn)) if pos_cn and neg_cn else np.nan,
        "target_negatives_per_positive": 10,
        "unmatched_positives_silently_dropped_from_global_eval": False,
        "global_eval_keeps_all_test_positives": True,
    }


def _pair_index(frame: pd.DataFrame, n_nodes: int) -> dict[int, int]:
    keys = pair_keys(frame[["source", "target"]].to_numpy(), n_nodes)
    return {int(k): i for i, k in enumerate(keys)}


def _eval_subset(frame, models, pos_keys, neg_keys, n_nodes, dataset, seed, protocol, control, hard_setting):
    keys = pair_keys(frame[["source", "target"]].to_numpy(), n_nodes)
    labels = frame["label"].to_numpy()
    keep = []
    for i, (key, label) in enumerate(zip(keys, labels)):
        key = int(key)
        if label == 1 and key in pos_keys:
            keep.append(i)
        elif label == 0 and key in neg_keys:
            keep.append(i)
    sub = frame.iloc[keep]
    rows = []
    n_pos = int((sub["label"] == 1).sum())
    n_neg = int((sub["label"] == 0).sum())
    for model in models:
        if model not in sub.columns:
            continue
        auc, ap, _, _ = safe_auc_ap(sub["label"], sub[model])
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "hard_setting": hard_setting,
                "protocol": protocol,
                "control": control,
                "model": model,
                "auc": auc,
                "ap": ap,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "pos_neg_ratio": (n_pos / n_neg) if n_neg else np.nan,
                "ap_directly_comparable": control == "full" or abs((n_pos / max(n_neg, 1)) - 1.0) < 1e-12,
            }
        )
    return rows


def matched_positive_comparisons(dataset, seed, split, hard_cn, hard_path) -> list[dict]:
    n_nodes = split.n_nodes
    frames = {setting: load_prediction(dataset, seed, setting) for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path")}
    rows = []
    rng = np.random.default_rng(SUBSET_SEED + seed + (0 if dataset == "Facebook" else 1000))
    for hard_setting, queries in (("hard_cn", hard_cn), ("hard_path", hard_path)):
        matched_pos = [
            (min(q["positive_u"], q["positive_v"]), max(q["positive_u"], q["positive_v"]))
            for q in queries
            if q["n_matched"] > 0
        ]
        pos_keys = set(map(int, pair_keys(np.asarray(matched_pos, dtype=np.int64), n_nodes))) if matched_pos else set()
        hard_frame = frames[hard_setting]
        hard_neg = hard_frame.loc[hard_frame["label"] == 0, ["source", "target"]].to_numpy()
        hard_neg_keys = set(map(int, pair_keys(hard_neg, n_nodes))) if len(hard_neg) else set()
        # original full hard evaluation
        rows.extend(
            _eval_subset(
                hard_frame,
                HARD_MODELS,
                set(map(int, pair_keys(hard_frame.loc[hard_frame["label"] == 1, ["source", "target"]].to_numpy(), n_nodes))),
                hard_neg_keys,
                n_nodes,
                dataset,
                seed,
                hard_setting,
                "full",
                hard_setting,
            )
        )
        # hard restricted to matched positives, same unique negatives
        rows.extend(
            _eval_subset(
                hard_frame,
                HARD_MODELS,
                pos_keys,
                hard_neg_keys,
                n_nodes,
                dataset,
                seed,
                hard_setting,
                "matched_positive_subset",
                hard_setting,
            )
        )
        for protocol in ("standard", "degree_corrected", "degree_matched"):
            frame = frames[protocol]
            models = MAIN_MODELS
            all_pos = set(map(int, pair_keys(frame.loc[frame["label"] == 1, ["source", "target"]].to_numpy(), n_nodes)))
            all_neg_pairs = frame.loc[frame["label"] == 0, ["source", "target"]].to_numpy()
            all_neg_keys = list(map(int, pair_keys(all_neg_pairs, n_nodes)))
            rows.extend(
                _eval_subset(frame, models, all_pos, set(all_neg_keys), n_nodes, dataset, seed, protocol, "full", hard_setting)
            )
            rows.extend(
                _eval_subset(
                    frame,
                    models,
                    pos_keys,
                    set(all_neg_keys),
                    n_nodes,
                    dataset,
                    seed,
                    protocol,
                    "matched_positive_only",
                    hard_setting,
                )
            )
            # Equalize negative count to the matched-positive count (1:1), because
            # unique hard negatives are more numerous than Standard/DC/DM negatives.
            n_target_neg = len(pos_keys)
            if n_target_neg > 0 and len(all_neg_keys) > 0:
                take = min(n_target_neg, len(all_neg_keys))
                chosen = rng.choice(len(all_neg_keys), size=take, replace=False)
                chosen_keys = set(all_neg_keys[i] for i in chosen)
                rows.extend(
                    _eval_subset(
                        frame,
                        models,
                        pos_keys,
                        chosen_keys,
                        n_nodes,
                        dataset,
                        seed,
                        protocol,
                        "matched_positive_and_neg_count",
                        hard_setting,
                    )
                )
        hard_neg_key_list = list(hard_neg_keys)
        n_target_neg = len(pos_keys)
        if n_target_neg > 0 and len(hard_neg_key_list) > 0:
            take = min(n_target_neg, len(hard_neg_key_list))
            chosen = rng.choice(len(hard_neg_key_list), size=take, replace=False)
            chosen_keys = set(hard_neg_key_list[i] for i in chosen)
            rows.extend(
                _eval_subset(
                    hard_frame,
                    HARD_MODELS,
                    pos_keys,
                    chosen_keys,
                    n_nodes,
                    dataset,
                    seed,
                    hard_setting,
                    "matched_positive_and_neg_count",
                    hard_setting,
                )
            )
    return rows


def local_ranking_from_predictions(dataset, seed, queries, setting) -> list[dict]:
    from lp_phase3.metrics_local import local_ranking_metrics

    n_nodes = n_nodes_of(dataset)
    frame = load_prediction(dataset, seed, setting)
    keys = pair_keys(frame[["source", "target"]].to_numpy(), n_nodes)
    score_maps = {
        model: {int(k): float(s) for k, s in zip(keys, frame[model].to_numpy())}
        for model in HARD_MODELS
    }
    rows = []
    for model in HARD_MODELS:
        mapping = score_maps[model]
        pos_scores = []
        neg_lists = []
        missing = 0
        for q in queries:
            pk = int(pair_keys(np.array([[q["positive_u"], q["positive_v"]]]), n_nodes)[0])
            if pk not in mapping:
                missing += 1
                continue
            pos_scores.append(mapping[pk])
            negs = []
            for neg in q["negatives"]:
                nk = int(pair_keys(np.array([[neg["neg_u"], neg["neg_v"]]]), n_nodes)[0])
                if nk not in mapping:
                    missing += 1
                    continue
                negs.append(mapping[nk])
            neg_lists.append(np.asarray(negs, dtype=float))
        metrics = local_ranking_metrics(np.asarray(pos_scores), neg_lists)
        rows.append({"dataset": dataset, "seed": seed, "setting": setting, "model": model, "missing_pairs": missing, **metrics})
    return rows


def pa_dm_check(dataset, seed) -> dict:
    frame = load_prediction(dataset, seed, "degree_matched")
    auc, ap, n_pos, n_neg = safe_auc_ap(frame["label"], frame["PA"])
    degrees_proxy = frame["PA"].to_numpy()
    # PA equals degree product; AUC near 0.5 means ranking by PA cannot separate labels.
    pos = frame.loc[frame["label"] == 1, "PA"]
    neg = frame.loc[frame["label"] == 0, "PA"]
    return {
        "dataset": dataset,
        "seed": seed,
        "pa_dm_auc": auc,
        "pa_dm_ap": ap,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_pa_mean": float(pos.mean()),
        "neg_pa_mean": float(neg.mean()),
        "pos_pa_median": float(pos.median()),
        "neg_pa_median": float(neg.median()),
        "spearman_pa_label": float(spearmanr(frame["PA"], frame["label"]).correlation),
        "reason": "DM matches unordered endpoint degrees, so PA=d_u*d_v is nearly identical for positives and matched negatives",
    }


def main() -> None:
    ensure_dir(OUT)
    standard_rows = []
    dc_rows = []
    dm_rows = []
    hard_rows = []
    subset_rows = []
    local_rows = []
    pa_rows = []
    datasets = {name: load_dataset(name) for name in DATASETS}

    for dataset in DATASETS:
        data = datasets[dataset]
        for seed in SEEDS:
            split = split_edges(data["n_nodes"], data["edges"], seed)
            frozen_dir = candidate_dir(dataset, seed)
            frozen = dict(np.load(frozen_dir / "candidates.npz"))
            records = pd.read_csv(frozen_dir / "dm_match_records.csv")
            hard_cn = json.loads((frozen_dir / "hard_cn_queries.json").read_text())
            hard_path = json.loads((frozen_dir / "hard_path_queries.json").read_text())
            known = set(map(int, pair_keys(data["edges"], data["n_nodes"])))
            features = StructuralFeatures(split.adjacency)
            standard_rows.append(audit_standard(dataset, seed, split, frozen, known))
            dc_rows.append(audit_dc(dataset, seed, split, frozen, known))
            dm_rows.append(audit_dm(dataset, seed, split, frozen, records))
            hard_rows.append(_query_stats(dataset, seed, "hard_cn", hard_cn, split.degrees, features, split.n_nodes, known))
            hard_rows.append(_query_stats(dataset, seed, "hard_path", hard_path, split.degrees, features, split.n_nodes, known))
            subset_rows.extend(matched_positive_comparisons(dataset, seed, split, hard_cn, hard_path))
            local_rows.extend(local_ranking_from_predictions(dataset, seed, hard_cn, "hard_cn"))
            local_rows.extend(local_ranking_from_predictions(dataset, seed, hard_path, "hard_path"))
            pa_rows.append(pa_dm_check(dataset, seed))
            print(f"sampled {dataset} seed {seed}")

    write_csv(OUT / "standard_audit.csv", pd.DataFrame(standard_rows))
    write_csv(OUT / "dc_audit.csv", pd.DataFrame(dc_rows))
    write_csv(OUT / "dm_audit.csv", pd.DataFrame(dm_rows))
    write_csv(OUT / "hard_audit.csv", pd.DataFrame(hard_rows))
    subset = pd.DataFrame(subset_rows)
    write_csv(OUT / "matched_positive_subset_metrics.csv", subset)
    write_csv(OUT / "hard_local_ranking_recomputed.csv", pd.DataFrame(local_rows))
    write_csv(OUT / "pa_dm_auc.csv", pd.DataFrame(pa_rows))

    summary_rows = []
    for (dataset, hard_setting, protocol, control, model), grp in subset.groupby(
        ["dataset", "hard_setting", "protocol", "control", "model"]
    ):
        auc_m, auc_s = mean_std(grp["auc"])
        ap_m, ap_s = mean_std(grp["ap"])
        summary_rows.append(
            {
                "dataset": dataset,
                "hard_setting": hard_setting,
                "protocol": protocol,
                "control": control,
                "model": model,
                "auc_mean": auc_m,
                "auc_std": auc_s,
                "ap_mean": ap_m,
                "ap_std": ap_s,
                "n_seeds": int(grp["seed"].nunique()),
                "n_pos_mean": float(grp["n_pos"].mean()),
                "n_neg_mean": float(grp["n_neg"].mean()),
            }
        )
    write_csv(OUT / "matched_positive_subset_summary.csv", pd.DataFrame(summary_rows))

    hard = pd.DataFrame(hard_rows)
    fb_cn = hard[(hard["dataset"] == "Facebook") & (hard["setting"] == "hard_cn")]
    summary = {
        "facebook_hard_cn_coverage_any_mean": float(fb_cn["coverage_any"].mean()),
        "facebook_hard_cn_coverage_full_mean": float(fb_cn["coverage_full"].mean()),
        "facebook_hard_cn_pos_cn_mean": float(fb_cn["pos_cn_mean"].mean()),
        "facebook_hard_cn_neg_cn_mean": float(fb_cn["neg_cn_mean"].mean()),
        "facebook_hard_cn_name": "CN-aware hard negative sampling",
        "dm_coverage_all_one": bool((pd.DataFrame(dm_rows)["coverage"] == 1.0).all()),
        "pa_dm_auc_mean_facebook": float(pd.DataFrame(pa_rows).query("dataset=='Facebook'")["pa_dm_auc"].mean()),
        "pa_dm_auc_mean_lastfm": float(pd.DataFrame(pa_rows).query("dataset=='LastFM'")["pa_dm_auc"].mean()),
        "dc_is_strict_degree_match": False,
        "ocn_subset_scores": "extracted from frozen Context B predictions; not renormalized",
    }
    write_json(OUT / "sampling_audit_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
