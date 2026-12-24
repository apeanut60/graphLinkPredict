"""A4: audit OCN mapping, context dependence, ablation switches, and component effects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    AUDIT,
    DATASETS,
    ORIGINAL_SEEDS,
    PHASE3,
    SEEDS,
    SETTINGS,
    candidate_dir,
    ensure_dir,
    load_prediction,
    mean_std,
    n_nodes_of,
    pair_keys,
    phase3_ckpt_dir,
    safe_auc_ap,
    write_csv,
    write_json,
)
from lp_analysis.data import split_edges
from lp_phase2.data import load_dataset
from lp_phase3.ocn_context import (
    compute_context_stats,
    predict_with_frozen_stats,
    score_agreement,
    two_pass_chunked_scores,
)
from lp_v2.ocn import OCNModel, OCNNet


OUT = AUDIT / "ocn_audit"


def context_composition(dataset, seed) -> dict:
    frozen = np.load(candidate_dir(dataset, seed) / "candidates.npz")
    n_nodes = n_nodes_of(dataset)
    val = set(map(int, pair_keys(frozen["val_union"], n_nodes)))
    test = set(map(int, pair_keys(frozen["test_union"], n_nodes)))
    context_a = set(map(int, pair_keys(frozen["context_a"], n_nodes)))
    val_std = set(map(int, pair_keys(np.vstack([frozen["val_pos"], frozen["val_neg"]]), n_nodes)))
    test_std = set(map(int, pair_keys(np.vstack([frozen["test_pos"], frozen["test_neg"]]), n_nodes)))
    return {
        "dataset": dataset,
        "seed": seed,
        "n_val_union": len(val),
        "n_test_union": len(test),
        "n_context_a": len(context_a),
        "val_test_intersection": len(val & test),
        "val_equals_test": val == test,
        "test_contains_val_standard": val_std <= test,
        "val_contains_test_standard": test_std <= val,
        "test_minus_val": len(test - val),
        "val_minus_test": len(val - test),
        "context_a_subset_of_test": context_a <= test,
        "test_candidates_in_val_union": len(test_std & val),
        "validation_context_definition": "frozen val Standard/DC/DM unlabeled union",
        "test_context_definition": "frozen Standard/DC/DM/Hard-CN/Hard-Path union = Context B",
    }


def cross_setting_score_consistency(dataset, seed) -> dict:
    n_nodes = n_nodes_of(dataset)
    maps = {}
    for setting in SETTINGS:
        frame = load_prediction(dataset, seed, setting)
        keys = pair_keys(frame[["source", "target"]].to_numpy(), n_nodes)
        maps[setting] = {int(k): float(s) for k, s in zip(keys, frame["OCN"].to_numpy())}
    settings = list(SETTINGS)
    max_diff = 0.0
    n_compared = 0
    n_mismatch = 0
    for i, left in enumerate(settings):
        for right in settings[i + 1 :]:
            shared = set(maps[left]) & set(maps[right])
            for key in shared:
                diff = abs(maps[left][key] - maps[right][key])
                max_diff = max(max_diff, diff)
                n_compared += 1
                if diff > 1e-6:
                    n_mismatch += 1
    return {
        "dataset": dataset,
        "seed": seed,
        "n_pairwise_shared_comparisons": n_compared,
        "n_score_mismatch_gt_1e-6": n_mismatch,
        "max_abs_diff": max_diff,
        "same_pair_consistent_across_settings": n_mismatch == 0,
    }


def ablation_switch_audit() -> pd.DataFrame:
    rows = []
    for variant, expected in (
        ("full", "normalize + orthogonalize + normalize"),
        ("orth", "orthogonalize only"),
        ("normalized", "normalize only"),
        ("base", "raw CN1/CN2"),
    ):
        net = OCNNet(8, {"hiddim": 4, "dropout": 0.0, "predictor_dropout": 0.0, "ln": False, "lnnn": False, "tailact": False, "variant": variant})
        rows.append(
            {
                "variant": variant,
                "predictor_variant_attr": net.predictor.variant,
                "expected_behavior": expected,
                "code": "lp_v2/ocn.py OCNPredictor.orthogonalize",
            }
        )
    return pd.DataFrame(rows)


def component_effects_from_ablation() -> pd.DataFrame:
    path = PHASE3 / "ocn_factorial" / "ocn_factorial_ablation.csv"
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path)
    write_csv(OUT / "ocn_factorial_ablation_source.csv", raw)
    # Expect columns including variant and auc
    rows = []
    variant_map = {
        "OCN-Base": "S00",
        "OCN-Orth": "S10",
        "OCN-normalizedCN": "S01",
        "Full-OCN": "S11",
        "base": "S00",
        "orth": "S10",
        "normalized": "S01",
        "full": "S11",
    }
    # detect columns
    variant_col = "model" if "model" in raw.columns else ("variant" if "variant" in raw.columns else None)
    auc_col = "auc" if "auc" in raw.columns else None
    seed_col = "split_seed" if "split_seed" in raw.columns else "seed"
    setting_col = "setting" if "setting" in raw.columns else "evaluation_setting"
    if variant_col is None or auc_col is None:
        return pd.DataFrame()
    for (dataset, seed, setting), grp in raw.groupby(["dataset", seed_col, setting_col]):
        scores = {}
        for rec in grp.itertuples(index=False):
            name = getattr(rec, variant_col)
            key = variant_map.get(str(name), None)
            if key:
                scores[key] = float(getattr(rec, auc_col))
        if set(scores) != {"S00", "S10", "S01", "S11"}:
            continue
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "setting": setting,
                "S00": scores["S00"],
                "S10": scores["S10"],
                "S01": scores["S01"],
                "S11": scores["S11"],
                "delta_O_given_N0": scores["S10"] - scores["S00"],
                "delta_O_given_N1": scores["S11"] - scores["S01"],
                "delta_N_given_O0": scores["S01"] - scores["S00"],
                "delta_N_given_O1": scores["S11"] - scores["S10"],
                "interaction": (scores["S11"] - scores["S01"]) - (scores["S10"] - scores["S00"]),
                "source": "recomputed_from_ablation_csv_original_precision",
            }
        )
    return pd.DataFrame(rows)


def sensitivity_and_twopass(dataset: str, seed: int) -> list[dict]:
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    frozen = np.load(candidate_dir(dataset, seed) / "candidates.npz")
    context = frozen["test_union"]
    model = OCNModel.load_checkpoint(phase3_ckpt_dir(dataset, seed) / "ocn.pt", split.adjacency, device="cpu")
    stats = compute_context_stats(model, context)
    full = predict_with_frozen_stats(model, context, stats, batch_size=0)
    rows = []
    # two-pass chunked
    for chunk in (1024, 4096, 8192):
        chunked = two_pass_chunked_scores(model, context, chunk_size=chunk)
        agree = score_agreement(full, chunked)
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "check": f"two_pass_chunk_{chunk}_vs_full",
                "max_abs_diff": float(np.max(np.abs(full - chunked))),
                "mean_abs_diff": float(np.mean(np.abs(full - chunked))),
                "spearman": agree.get("spearman", np.nan),
                "n": int(len(context)),
            }
        )
    # order permutation on a fixed subset, frozen stats from full context
    rng = np.random.default_rng(seed)
    subset_n = min(4000, len(context))
    idx = rng.choice(len(context), size=subset_n, replace=False)
    subset = context[idx]
    base = predict_with_frozen_stats(model, subset, stats, batch_size=0)
    perm = rng.permutation(subset_n)
    shuffled = subset[perm]
    shuffled_scores = predict_with_frozen_stats(model, shuffled, stats, batch_size=0)
    restored = np.empty_like(shuffled_scores)
    restored[perm] = shuffled_scores
    rows.append(
        {
            "dataset": dataset,
            "seed": seed,
            "check": "fixed_set_reorder",
            "max_abs_diff": float(np.max(np.abs(base - restored))),
            "mean_abs_diff": float(np.mean(np.abs(base - restored))),
            "spearman": float(score_agreement(base, restored).get("spearman", np.nan)),
            "n": int(subset_n),
        }
    )
    for batch in (256, 1024, 4096):
        batched = predict_with_frozen_stats(model, subset, stats, batch_size=batch)
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "check": f"chunk_size_{batch}_vs_fullbatch",
                "max_abs_diff": float(np.max(np.abs(base - batched))),
                "mean_abs_diff": float(np.mean(np.abs(base - batched))),
                "spearman": float(score_agreement(base, batched).get("spearman", np.nan)),
                "n": int(subset_n),
            }
        )
    # compare frozen prediction file Standard OCN vs rescoring Context B then extracting
    std = load_prediction(dataset, seed, "standard")
    mapping = {int(k): float(s) for k, s in zip(pair_keys(context, split.n_nodes), full)}
    extracted = np.array(
        [mapping[int(k)] for k in pair_keys(std[["source", "target"]].to_numpy(), split.n_nodes)],
        dtype=float,
    )
    file_scores = std["OCN"].to_numpy(dtype=float)
    rows.append(
        {
            "dataset": dataset,
            "seed": seed,
            "check": "reload_context_b_vs_frozen_standard_prediction",
            "max_abs_diff": float(np.max(np.abs(extracted - file_scores))),
            "mean_abs_diff": float(np.mean(np.abs(extracted - file_scores))),
            "spearman": float(score_agreement(extracted, file_scores).get("spearman", np.nan)),
            "n": int(len(file_scores)),
        }
    )
    return rows


def factorial_rescore_standard() -> pd.DataFrame:
    rows = []
    variants = {
        "OCN-Base": "ocn_base.pt",
        "OCN-Orth": "ocn_orth.pt",
        "OCN-normalizedCN": "ocn_normalized.pt",
        "Full-OCN": "ocn_full.pt",
    }
    for dataset in DATASETS:
        data = load_dataset(dataset)
        for seed in ORIGINAL_SEEDS:
            split = split_edges(data["n_nodes"], data["edges"], seed)
            frozen = np.load(candidate_dir(dataset, seed) / "candidates.npz")
            context = frozen["test_union"]
            std = load_prediction(dataset, seed, "standard")
            std_pairs = std[["source", "target"]].to_numpy()
            for name, fname in variants.items():
                path = phase3_ckpt_dir(dataset, seed) / fname
                if not path.exists():
                    rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "variant": name,
                            "status": "missing_checkpoint",
                            "auc": np.nan,
                        }
                    )
                    continue
                model = OCNModel.load_checkpoint(path, split.adjacency, device="cpu")
                stats = compute_context_stats(model, context)
                scores_ctx = predict_with_frozen_stats(model, context, stats, batch_size=0)
                mapping = {int(k): float(s) for k, s in zip(pair_keys(context, split.n_nodes), scores_ctx)}
                scores = np.array([mapping[int(k)] for k in pair_keys(std_pairs, split.n_nodes)], dtype=float)
                auc, ap, n_pos, n_neg = safe_auc_ap(std["label"], scores)
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "variant": name,
                        "setting": "standard",
                        "status": "rescored_from_frozen_checkpoint",
                        "auc": auc,
                        "ap": ap,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "checkpoint": str(path),
                    }
                )
            print(f"factorial rescore {dataset} seed {seed}")
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dir(OUT)
    comp_rows = []
    consist_rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            comp_rows.append(context_composition(dataset, seed))
            consist_rows.append(cross_setting_score_consistency(dataset, seed))
    write_csv(OUT / "context_composition.csv", pd.DataFrame(comp_rows))
    write_csv(OUT / "cross_setting_ocn_score_consistency.csv", pd.DataFrame(consist_rows))
    write_csv(OUT / "ablation_switch_audit.csv", ablation_switch_audit())

    effects = component_effects_from_ablation()
    if len(effects):
        write_csv(OUT / "component_effects_recomputed.csv", effects)
        means = []
        for (dataset, setting), grp in effects.groupby(["dataset", "setting"]):
            means.append(
                {
                    "dataset": dataset,
                    "setting": setting,
                    "n_seeds": int(grp["seed"].nunique()),
                    "delta_O_given_N0_mean": float(grp["delta_O_given_N0"].mean()),
                    "delta_O_given_N1_mean": float(grp["delta_O_given_N1"].mean()),
                    "delta_N_given_O0_mean": float(grp["delta_N_given_O0"].mean()),
                    "delta_N_given_O1_mean": float(grp["delta_N_given_O1"].mean()),
                    "interaction_mean": float(grp["interaction"].mean()),
                    "S00_mean": float(grp["S00"].mean()),
                    "S10_mean": float(grp["S10"].mean()),
                    "S01_mean": float(grp["S01"].mean()),
                    "S11_mean": float(grp["S11"].mean()),
                }
            )
        write_csv(OUT / "component_effects_means.csv", pd.DataFrame(means))

    sens_rows = []
    for dataset in DATASETS:
        for seed in ORIGINAL_SEEDS:
            sens_rows.extend(sensitivity_and_twopass(dataset, seed))
            print(f"ocn sensitivity {dataset} seed {seed}")
    write_csv(OUT / "ocn_sensitivity_no_train.csv", pd.DataFrame(sens_rows))

    factorial = factorial_rescore_standard()
    write_csv(OUT / "factorial_standard_rescore.csv", factorial)

    payload = {
        "val_and_test_contexts_identical": bool(pd.DataFrame(comp_rows)["val_equals_test"].any()),
        "any_test_standard_in_val_union": bool((pd.DataFrame(comp_rows)["test_candidates_in_val_union"] > 0).any()),
        "cross_setting_scores_consistent": bool(pd.DataFrame(consist_rows)["same_pair_consistent_across_settings"].all()),
        "max_cross_setting_abs_diff": float(pd.DataFrame(consist_rows)["max_abs_diff"].max()),
        "two_pass_max_abs_diff": float(
            pd.DataFrame(sens_rows).loc[
                pd.DataFrame(sens_rows)["check"].str.startswith("two_pass"), "max_abs_diff"
            ].max()
        )
        if sens_rows
        else np.nan,
        "early_stopping_change_under_new_val_context": "unverified_without_retraining",
        "official_implementation_ran": False,
        "implementation_class": "Adapted implementation",
        "paper": "Wang, Wang, Zhang, NeurIPS 2025, arXiv:2505.19719",
        "official_commit_claimed": "530c142779f3039fd978e97a2e775426d9d3d49f",
    }
    write_json(OUT / "ocn_audit_summary.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
