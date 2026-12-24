"""Frozen-checkpoint diagnostics for Refined-GAE and related models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from lp_analysis.metrics import assign_cn_groups, safe_auc_ap

from .config import ORIGINAL_SEEDS, PHASE3_ROOT
from .evaluate import evaluate_historical_seed, score_models_on_pairs, setting_candidates
from .load import load_historical_models, load_split_bundle
from .candidates import load_frozen


DIAG_MODELS = ["PA", "GAE-dot", "GAE-LR", "Refined-GAE-adapted", "node2vec"]


def _corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    return float(pearsonr(x, y).statistic), float(spearmanr(x, y).statistic)


def score_degree_diagnostics(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS):
    rows = []
    dist_rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            models = load_historical_models(dataset, seed, split)
            frozen = load_frozen(dataset, seed)
            cand = setting_candidates(split, frozen)
            context = cand["test_union"]
            refined_emb = models["refined"].encode_numpy()
            gae_emb = models["legacy"].gae_emb
            n2v_emb = models["node2vec"].embedding
            for setting in ("standard", "degree_corrected", "degree_matched"):
                pairs, labels = cand[setting]
                scores = score_models_on_pairs(models, features, pairs, models["ocn_historical"], context)
                feat = features.transform(pairs)
                deg_prod = split.degrees[pairs[:, 0]] * split.degrees[pairs[:, 1]]
                dmin = np.minimum(split.degrees[pairs[:, 0]], split.degrees[pairs[:, 1]])
                dmax = np.maximum(split.degrees[pairs[:, 0]], split.degrees[pairs[:, 1]])
                for model in DIAG_MODELS:
                    for subset, mask in (
                        ("all", np.ones(len(labels), dtype=bool)),
                        ("positive", labels == 1),
                        ("negative", labels == 0),
                    ):
                        for target_name, target in (
                            ("degree_product", deg_prod),
                            ("dmin", dmin),
                            ("dmax", dmax),
                            ("CN", feat["CN"].to_numpy()),
                            ("L3-norm", feat["L3-norm"].to_numpy()),
                        ):
                            pear, spear = _corr(scores[model][mask], target[mask])
                            rows.append(
                                {
                                    "dataset": dataset,
                                    "split_seed": seed,
                                    "setting": setting,
                                    "model": model,
                                    "subset": subset,
                                    "target": target_name,
                                    "pearson": pear,
                                    "spearman": spear,
                                    "n": int(mask.sum()),
                                }
                            )
                    for label_value, name in ((1, "positive"), (0, "negative")):
                        vals = scores[model][labels == label_value]
                        dist_rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "setting": setting,
                                "model": model,
                                "label": name,
                                "mean": float(vals.mean()),
                                "std": float(vals.std(ddof=1)),
                                "median": float(np.median(vals)),
                                "q25": float(np.quantile(vals, 0.25)),
                                "q75": float(np.quantile(vals, 0.75)),
                            }
                        )
                    groups = assign_cn_groups(features.common_neighbors(pairs))
                    # degree-binned AUC using dmax bins
                    bins = np.array(["0" if d == 0 else ("1-2" if d <= 2 else ("3-10" if d <= 10 else ">10")) for d in dmax])
                    for bin_name in ("0", "1-2", "3-10", ">10"):
                        mask = bins == bin_name
                        auc, ap, n_pos, n_neg = safe_auc_ap(labels[mask], scores[model][mask])
                        if n_pos < 10 or n_neg < 10:
                            auc = np.nan
                        rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "setting": setting,
                                "model": model,
                                "subset": f"dmax_bin:{bin_name}",
                                "target": "auc",
                                "pearson": auc,
                                "spearman": ap,
                                "n": int(mask.sum()),
                            }
                        )
            # embedding norms
            for name, emb in (("GAE", gae_emb), ("Refined-GAE-adapted", refined_emb), ("node2vec", n2v_emb)):
                norms = np.linalg.norm(emb, axis=1)
                pear, spear = _corr(norms, split.degrees)
                iso = split.degrees == 0
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": seed,
                        "setting": "embedding",
                        "model": name,
                        "subset": "all_nodes",
                        "target": "norm_vs_degree",
                        "pearson": pear,
                        "spearman": spear,
                        "n": int(split.n_nodes),
                        "isolate_norm_mean": float(norms[iso].mean()) if iso.any() else np.nan,
                        "nonisolated_norm_mean": float(norms[~iso].mean()),
                    }
                )
    corr = pd.DataFrame(rows)
    dist = pd.DataFrame(dist_rows)
    out = PHASE3_ROOT / "refined_gae_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    corr.to_csv(out / "score_degree_correlations.csv", index=False)
    dist.to_csv(out / "score_distributions.csv", index=False)
    emb = corr[corr["setting"] == "embedding"].copy()
    emb.to_csv(out / "embedding_norm_statistics.csv", index=False)
    return corr, dist


def write_refined_diagnostics_md(corr: pd.DataFrame, matrix: pd.DataFrame | None = None) -> None:
    lines = [
        "# Refined-GAE-adapted diagnostics",
        "",
        "This file records frozen-checkpoint diagnostics. It does not treat mixed positive/negative correlations as a mechanism proof.",
        "",
    ]
    focus = corr[
        (corr["model"] == "Refined-GAE-adapted")
        & (corr["target"] == "degree_product")
        & (corr["subset"].isin(["positive", "negative"]))
    ]
    if not focus.empty:
        lines.append("## Score vs degree product")
        lines.append("")
        lines.append(
            focus.groupby(["dataset", "setting", "subset"])[["pearson", "spearman"]].mean().to_string()
        )
        lines.append("")
    if matrix is not None and not matrix.empty:
        lines.append("## Train/test sampling matrix")
        lines.append("")
        lines.append(matrix.to_string(index=False))
        lines.append("")
    (PHASE3_ROOT / "refined_gae_diagnostics" / "refined_gae_diagnostics.md").write_text("\n".join(lines))
