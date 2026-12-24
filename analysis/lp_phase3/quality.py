"""Degree-matching and hard-negative quality diagnostics. No model scores are used."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from lp_analysis.features import StructuralFeatures
from lp_analysis.metrics import assign_cn_groups
from lp_phase2.protocol import unique_union_pairs

from .candidates import load_frozen
from .config import ALL_SEEDS, PHASE3_ROOT
from .load import load_split_bundle


def _endpoint_stats(pairs: np.ndarray, degrees: np.ndarray) -> dict:
    if len(pairs) == 0:
        return {k: np.nan for k in [
            "deg_mean", "deg_median", "deg_q25", "deg_q75", "dmin_mean", "dmax_mean",
            "prod_mean", "ratio_mean", "isolate_any", "isolate_both",
        ]}
    du = degrees[pairs[:, 0]].astype(float)
    dv = degrees[pairs[:, 1]].astype(float)
    dmin = np.minimum(du, dv)
    dmax = np.maximum(du, dv)
    both = np.concatenate([du, dv])
    ratio = np.divide(dmax, np.maximum(dmin, 1.0))
    return {
        "deg_mean": float(both.mean()),
        "deg_median": float(np.median(both)),
        "deg_q25": float(np.quantile(both, 0.25)),
        "deg_q75": float(np.quantile(both, 0.75)),
        "dmin_mean": float(dmin.mean()),
        "dmax_mean": float(dmax.mean()),
        "prod_mean": float((du * dv).mean()),
        "ratio_mean": float(ratio.mean()),
        "isolate_any": float(((du == 0) | (dv == 0)).mean()),
        "isolate_both": float(((du == 0) & (dv == 0)).mean()),
        "dmin": dmin,
        "dmax": dmax,
        "prod": du * dv,
        "ratio": ratio,
        "endpoint_degrees": both,
    }


def _smd(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1))) if len(a) > 1 and len(b) > 1 else np.nan
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0 if np.isclose(a.mean(), b.mean()) else np.nan
    return float((a.mean() - b.mean()) / pooled)


def _joint_bins(pairs: np.ndarray, degrees: np.ndarray) -> pd.DataFrame:
    rows = []
    for u, v in pairs:
        dmin = int(min(degrees[u], degrees[v]))
        dmax = int(max(degrees[u], degrees[v]))
        rows.append(
            {
                "dmin_bin": "0" if dmin == 0 else str(int(np.floor(np.log2(dmin + 1)))),
                "dmax_bin": "0" if dmax == 0 else str(int(np.floor(np.log2(dmax + 1)))),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["dmin_bin", "dmax_bin", "count", "proportion"])
    counts = frame.value_counts(["dmin_bin", "dmax_bin"]).reset_index(name="count")
    counts["proportion"] = counts["count"] / counts["count"].sum()
    return counts


def degree_matching_tables(datasets=("Facebook", "LastFM"), seeds=ALL_SEEDS):
    quality_rows = []
    joint_rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            payload = frozen["payload"]
            records = frozen["dm_records"]
            settings = {
                "positive": split.test_pos,
                "standard": split.test_neg,
                "degree_corrected": payload["dc_neg"],
                "degree_matched": payload["dm_neg"],
            }
            pos_stats = _endpoint_stats(split.test_pos, split.degrees)
            for name, pairs in settings.items():
                stats = _endpoint_stats(pairs, split.degrees)
                row = {
                    "dataset": dataset,
                    "split_seed": seed,
                    "candidate_set": name,
                    "n_pairs": int(len(pairs)),
                    **{k: stats[k] for k in stats if not isinstance(stats[k], np.ndarray)},
                }
                if name != "positive":
                    row.update(
                        {
                            "ks_dmin": float(ks_2samp(pos_stats["dmin"], stats["dmin"]).statistic),
                            "ks_dmax": float(ks_2samp(pos_stats["dmax"], stats["dmax"]).statistic),
                            "ks_prod": float(ks_2samp(pos_stats["prod"], stats["prod"]).statistic),
                            "wasserstein_dmin": float(wasserstein_distance(pos_stats["dmin"], stats["dmin"])),
                            "wasserstein_dmax": float(wasserstein_distance(pos_stats["dmax"], stats["dmax"])),
                            "wasserstein_prod": float(wasserstein_distance(pos_stats["prod"], stats["prod"])),
                            "smd_dmin": _smd(stats["dmin"], pos_stats["dmin"]),
                            "smd_dmax": _smd(stats["dmax"], pos_stats["dmax"]),
                            "smd_prod": _smd(stats["prod"], pos_stats["prod"]),
                        }
                    )
                if name == "degree_matched":
                    row["match_failure_rate"] = float((~records["matched"].astype(bool)).mean())
                    row["tolerance_expansion_rate"] = float((records["expansions"].fillna(0) > 0).mean())
                    row["mean_abs_err"] = float(records.loc[records["matched"].astype(bool), "abs_err"].mean())
                    row["coverage"] = float(records["matched"].astype(bool).mean())
                quality_rows.append(row)
                bins = _joint_bins(pairs, split.degrees)
                bins.insert(0, "candidate_set", name)
                bins.insert(0, "split_seed", seed)
                bins.insert(0, "dataset", dataset)
                joint_rows.append(bins)
    quality = pd.DataFrame(quality_rows)
    joint = pd.concat(joint_rows, ignore_index=True)
    out = PHASE3_ROOT / "negative_sampling"
    quality.to_csv(out / "degree_matching_quality.csv", index=False)
    joint.to_csv(out / "degree_matching_joint_distribution.csv", index=False)
    return quality, joint


def hard_negative_quality(datasets=("Facebook", "LastFM"), seeds=ALL_SEEDS):
    rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            for mode, queries in (("hard_cn", frozen["hard_cn"]), ("hard_path", frozen["hard_path"])):
                pos_cn = []
                neg_cn = []
                pos_iso = []
                neg_iso = []
                n_matched = []
                expansions = []
                for query in queries:
                    pu, pv = query["positive_u"], query["positive_v"]
                    pos_cn.append(query["positive_cn"])
                    pos_iso.append(int(split.degrees[pu] == 0 or split.degrees[pv] == 0))
                    n_matched.append(query["n_matched"])
                    expansions.append(query["expansions"])
                    for neg in query["negatives"]:
                        pair = np.array([[neg["neg_u"], neg["neg_v"]]], dtype=np.int64)
                        neg_cn.append(int(features.common_neighbors(pair)[0]))
                        neg_iso.append(int(split.degrees[neg["neg_u"]] == 0 or split.degrees[neg["neg_v"]] == 0))
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "setting": mode,
                        "n_positives": len(queries),
                        "coverage_any": float(np.mean([n > 0 for n in n_matched])),
                        "coverage_full": float(np.mean([n >= 10 for n in n_matched])),
                        "mean_negatives_per_positive": float(np.mean(n_matched)),
                        "mean_expansions": float(np.mean(expansions)),
                        "pos_cn_mean": float(np.mean(pos_cn)),
                        "neg_cn_mean": float(np.mean(neg_cn) if neg_cn else np.nan),
                        "pos_isolate_rate": float(np.mean(pos_iso)),
                        "neg_isolate_rate": float(np.mean(neg_iso) if neg_iso else np.nan),
                        "pos_cn0_rate": float(np.mean(np.array(pos_cn) == 0)),
                        "neg_cn0_rate": float(np.mean(np.array(neg_cn) == 0) if neg_cn else np.nan),
                    }
                )
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "hard_negatives"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "hard_negative_sampling_quality.csv", index=False)
    return frame


def write_degree_matching_diagnostics(quality: pd.DataFrame) -> None:
    lines = [
        "# Degree-matched negative sampling diagnostics",
        "",
        "These diagnostics use only candidate structure. Model scores were not used to choose the matching rule.",
        "",
    ]
    for dataset in quality["dataset"].unique():
        sub = quality[quality["dataset"] == dataset]
        lines.append(f"## {dataset}")
        lines.append("")
        summary = (
            sub.groupby("candidate_set")[
                ["isolate_any", "isolate_both", "prod_mean", "ks_prod", "wasserstein_prod", "smd_prod", "coverage"]
            ]
            .mean(numeric_only=True)
        )
        lines.append(summary.to_string())
        lines.append("")
    (PHASE3_ROOT / "negative_sampling" / "degree_matching_diagnostics.md").write_text("\n".join(lines))
