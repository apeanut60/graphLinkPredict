"""Course-report figures for phase 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import METHOD_COLORS, PHASE2_ROOT

PALETTE = {
    "blue_main": "#0F4D92",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_dataset_structure(stats: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    metrics = [("degree_mean", "Mean degree"), ("average_clustering", "Average clustering"), ("density", "Density")]
    colors = [PALETTE["blue_main"], PALETTE["teal"]]
    for ax, (col, title) in zip(axes, metrics):
        ax.bar(stats.dataset, stats[col], color=colors[: len(stats)])
        ax.set_title(title)
        ax.set_ylabel(col)
    fig.suptitle("Facebook vs LastFM topology; one observed graph per dataset, no error bars")
    _save(fig, path)


def plot_cross_rankings(summary: pd.DataFrame, path: Path):
    apply_style()
    main = summary[summary.variant.isin(["main", "union"])]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharey=False)
    panels = [
        ("Facebook", "standard"),
        ("LastFM", "standard"),
        ("Facebook", "degree_corrected"),
        ("LastFM", "degree_corrected"),
    ]
    for ax, (dataset, setting) in zip(axes.ravel(), panels):
        part = main[(main.dataset == dataset) & (main.setting == setting)].sort_values("auc_mean")
        colors = [METHOD_COLORS.get(m, "#767676") for m in part.model]
        ax.barh(part.model, part.auc_mean, xerr=part.auc_std, color=colors, capsize=2)
        ax.set_title(f"{dataset} / {setting}")
        ax.set_xlabel("ROC-AUC, mean ± sample SD over seeds 42/66/328")
        ax.set_xlim(0.45, 1.01)
    fig.suptitle("Within-dataset method ranking; OCN uses fixed union-context scoring")
    _save(fig, path)


def plot_degree_bias(summary: pd.DataFrame, path: Path):
    apply_style()
    main = summary[summary.variant.isin(["main", "union"])]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax, dataset in zip(axes, ["Facebook", "LastFM"]):
        std = main[(main.dataset == dataset) & (main.setting == "standard")].set_index("model")
        dc = main[(main.dataset == dataset) & (main.setting == "degree_corrected")].set_index("model")
        models = [m for m in std.index if m in dc.index]
        x = np.arange(len(models))
        ax.bar(x - 0.18, std.loc[models, "auc_mean"], 0.36, yerr=std.loc[models, "auc_std"], label="Standard", color=PALETTE["blue_main"], capsize=2)
        ax.bar(x + 0.18, dc.loc[models, "auc_mean"], 0.36, yerr=dc.loc[models, "auc_std"], label="Degree-corrected", color=PALETTE["red_strong"], capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=55, ha="right")
        ax.set_title(dataset)
        ax.set_ylabel("ROC-AUC")
        ax.legend(frameon=False)
    fig.suptitle("Standard vs degree-corrected AUC; error bars are sample SD over 3 seeds")
    _save(fig, path)


def plot_cn_groups(cn_metrics: pd.DataFrame, path: Path, models=None):
    apply_style()
    models = models or ["RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), sharey=True)
    panels = [
        ("Facebook", "standard"),
        ("LastFM", "standard"),
        ("Facebook", "degree_corrected"),
        ("LastFM", "degree_corrected"),
    ]
    groups = ["CN=0", "CN=1-2", "CN>=3"]
    for ax, (dataset, setting) in zip(axes.ravel(), panels):
        part = cn_metrics[(cn_metrics.dataset == dataset) & (cn_metrics.setting == setting) & (cn_metrics.model.isin(models))]
        x = np.arange(len(groups))
        width = 0.15
        for i, model in enumerate(models):
            means, stds = [], []
            for g in groups:
                vals = part[(part.model == model) & (part.cn_group == g)].auc.dropna()
                means.append(float(vals.mean()) if len(vals) else np.nan)
                stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            ax.bar(x + (i - 2) * width, means, width, yerr=stds, label=model, color=METHOD_COLORS.get(model, "#767676"), capsize=1)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(f"{dataset} / {setting}")
        ax.set_ylabel("ROC-AUC")
    axes[0, 1].legend(frameon=False, loc="lower right")
    fig.suptitle("CN-group AUC; error bars are sample SD over seeds 42/66/328")
    _save(fig, path)


def plot_topk_profiles(profiles: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    features = [("CN", "CN"), ("RA", "RA"), ("degree_u", "Endpoint degree u"), ("degree_ratio", "Degree ratio")]
    for ax, (col, title) in zip(axes.ravel(), features):
        for dataset, marker in (("Facebook", "o"), ("LastFM", "s")):
            part = profiles[(profiles.dataset == dataset) & (profiles.setting == "standard") & (profiles.subset == "topk")]
            means = part.groupby("model")[col].mean()
            ax.plot(means.index, means.values, marker=marker, label=dataset)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Standard Top-100 structural profile means; 3 seeds pooled for display")
    _save(fig, path)


def plot_ablation(metrics: pd.DataFrame, cn: pd.DataFrame, cost: pd.DataFrame, perf_path: Path, cost_path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    variants = ["OCN-Orth", "OCN-normalizedCN", "Full-OCN"]
    colors = [METHOD_COLORS[v] for v in variants]
    for ax, dataset in zip(axes, ["Facebook", "LastFM"]):
        part = metrics[(metrics.dataset == dataset) & (metrics.setting == "standard")]
        means = [part[part.model == v].auc.mean() for v in variants]
        stds = [part[part.model == v].auc.std(ddof=1) for v in variants]
        ax.bar(variants, means, yerr=stds, color=colors, capsize=3)
        ax.set_title(f"{dataset} Standard")
        ax.set_ylabel("ROC-AUC")
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("OCN ablation AUC; error bars are sample SD over 3 seeds")
    _save(fig, perf_path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, col, title in zip(axes, ["params", "infer_seconds"], ["Parameters", "Union-context inference seconds"]):
        for dataset, marker in (("Facebook", "o"), ("LastFM", "s")):
            part = cost[cost.dataset == dataset].groupby("variant")[col].mean()
            ax.plot(part.index, part.values, marker=marker, label=dataset)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
    axes[0].legend(frameon=False)
    fig.suptitle("OCN ablation cost; Full-OCN reuses the main checkpoint")
    _save(fig, cost_path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    groups = ["CN=0", "CN=1-2", "CN>=3"]
    for ax, dataset in zip(axes, ["Facebook", "LastFM"]):
        part = cn[(cn.dataset == dataset) & (cn.setting == "standard")]
        x = np.arange(len(groups))
        width = 0.25
        for i, variant in enumerate(variants):
            means = [part[(part.variant == variant) & (part.cn_group == g)].auc.mean() for g in groups]
            ax.bar(x + (i - 1) * width, means, width, label=variant, color=METHOD_COLORS[variant])
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(dataset)
        ax.set_ylabel("ROC-AUC")
    axes[1].legend(frameon=False)
    fig.suptitle("OCN ablation by CN group, Standard setting, 3-seed mean")
    _save(fig, PHASE2_ROOT / "figures" / "ocn_ablation_cn_groups.png")


def plot_missingness(metrics: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    models = ["RA", "node2vec", "Refined-GAE-adapted", "OCN", "Struct-LR", "GAE-dot"]
    for ax, dataset in zip(axes, ["Facebook", "LastFM"]):
        part = metrics[(metrics.dataset == dataset) & (metrics.setting == "standard")]
        x = np.arange(len(models))
        for i, cond in enumerate(["uniform", "node_centric"]):
            means, stds = [], []
            for model in models:
                vals = part[(part.condition == cond) & (part.model == model)].auc
                means.append(float(vals.mean()))
                stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            ax.bar(x + (i - 0.5) * 0.36, means, 0.36, yerr=stds, label=cond, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=40, ha="right")
        ax.set_title(dataset)
        ax.set_ylabel("Standard ROC-AUC")
        ax.legend(frameon=False)
    fig.suptitle("Missing structure edges, 75% of original structure kept; error bars = sample SD over 3 seeds")
    _save(fig, path)


def plot_cost(cost: pd.DataFrame, path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for dataset, marker in (("Facebook", "o"), ("LastFM", "s")):
        part = cost[cost.dataset == dataset]
        ax.scatter(part.train_seconds, part.auc_mean, marker=marker, label=dataset)
        for _, row in part.iterrows():
            ax.annotate(row.model, (row.train_seconds, row.auc_mean), fontsize=7)
    ax.set_xlabel("Training seconds")
    ax.set_ylabel("Standard ROC-AUC mean")
    ax.set_title("Performance vs training cost; 3-seed mean AUC")
    ax.legend(frameon=False)
    _save(fig, path)
