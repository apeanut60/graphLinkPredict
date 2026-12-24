"""A6: verify Refined-GAE correlations and train-test sampling matrix from available assets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import (
    AUDIT,
    DATASETS,
    ORIGINAL_SEEDS,
    PHASE3,
    SEEDS,
    ensure_dir,
    load_prediction,
    mean_std,
    write_csv,
    write_json,
)


OUT = AUDIT / "refined_gae"


def correlation_rows() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for setting in ("standard", "degree_corrected", "degree_matched"):
                frame = load_prediction(dataset, seed, setting)
                for model in ("Refined-GAE-adapted", "GAE-dot", "node2vec"):
                    for label, name in ((1, "positive"), (0, "negative")):
                        sub = frame[frame["label"] == label]
                        if len(sub) < 3:
                            continue
                        score = sub[model].to_numpy(dtype=float)
                        prod = sub["PA"].to_numpy(dtype=float)
                        sp = spearmanr(score, prod).correlation
                        pr = pearsonr(score, prod).statistic if np.std(score) > 0 and np.std(prod) > 0 else np.nan
                        rows.append(
                            {
                                "dataset": dataset,
                                "seed": seed,
                                "setting": setting,
                                "model": model,
                                "subset": name,
                                "n": int(len(sub)),
                                "spearman_score_degree_product": float(sp) if sp is not None else np.nan,
                                "pearson_score_degree_product": float(pr) if pr is not None else np.nan,
                            }
                        )
    return pd.DataFrame(rows)


def train_test_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = PHASE3 / "refined_gae_diagnostics" / "train_test_sampling_matrix.csv"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.read_csv(path)
    # Mark missing combinations explicitly.
    expected = []
    for dataset in DATASETS:
        for seed in ORIGINAL_SEEDS:
            for model in ("GAE-dot", "Refined-GAE-adapted"):
                for train in ("standard", "degree_corrected", "degree_matched"):
                    for test in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                        expected.append((dataset, seed, model, train, test))
    have = set(
        zip(raw["dataset"], raw["split_seed"], raw["model"], raw["training_sampling"], raw["setting"])
    )
    missing_rows = []
    for item in expected:
        if item not in have:
            missing_rows.append(
                {
                    "dataset": item[0],
                    "seed": item[1],
                    "model": item[2],
                    "training_sampling": item[3],
                    "setting": item[4],
                    "status": "Not run",
                }
            )
    return raw, pd.DataFrame(missing_rows)


def main() -> None:
    ensure_dir(OUT)
    corr = correlation_rows()
    write_csv(OUT / "score_degree_correlations.csv", corr)
    summary_rows = []
    for keys, grp in corr.groupby(["dataset", "setting", "model", "subset"]):
        m, s = mean_std(grp["spearman_score_degree_product"])
        summary_rows.append(
            {
                "dataset": keys[0],
                "setting": keys[1],
                "model": keys[2],
                "subset": keys[3],
                "spearman_mean": m,
                "spearman_std": s,
                "n_seeds": int(grp["seed"].nunique()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    write_csv(OUT / "score_degree_correlation_summary.csv", summary)

    raw, missing = train_test_matrix()
    if len(raw):
        write_csv(OUT / "train_test_sampling_matrix_source.csv", raw)
        agg = (
            raw.groupby(["dataset", "model", "training_sampling", "setting"], as_index=False)
            .agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"), n_seeds=("split_seed", "nunique"))
        )
        write_csv(OUT / "train_test_sampling_matrix_means.csv", agg)
    write_csv(OUT / "train_test_missing_combinations.csv", missing)

    lastfm_dc_neg = summary[
        (summary["dataset"] == "LastFM")
        & (summary["setting"] == "degree_corrected")
        & (summary["model"] == "Refined-GAE-adapted")
        & (summary["subset"] == "negative")
    ]
    payload = {
        "lastfm_refined_dc_negative_spearman_mean": float(lastfm_dc_neg["spearman_mean"].iloc[0]) if len(lastfm_dc_neg) else np.nan,
        "n_missing_train_test_combinations": int(len(missing)),
        "per_candidate_control_predictions_exist": False,
        "matrix_source": "phase3 summary CSV; cannot independently rescore without per-candidate control predictions",
        "gae_dot_recovery_does_not_prove_refined_mechanism": True,
    }
    write_json(OUT / "refined_gae_audit_summary.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
