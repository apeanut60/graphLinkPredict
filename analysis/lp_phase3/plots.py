"""Publication-style phase-3 figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import METHOD_COLORS, PHASE3_ROOT

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}
SETTING_COLORS = {
    "standard": PALETTE["blue_main"],
    "degree_corrected": PALETTE["teal"],
    "degree_matched": PALETTE["red_strong"],
    "hard_cn": PALETTE["violet"],
    "hard_path": PALETTE["green_3"],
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
            "axes.linewidth": 1.5,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, path: Path, tight: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _grouped_auc_bars(ax, sub, models, settings):
    means = sub.groupby(["model", "setting"])["auc"].mean().unstack()
    stds = sub.groupby(["model", "setting"])["auc"].std().unstack()
    x = np.arange(len(models))
    width = 0.25
    for i, setting in enumerate(settings):
        vals = [means.loc[m, setting] if m in means.index and setting in means.columns else np.nan for m in models]
        err = [stds.loc[m, setting] if m in stds.index and setting in stds.columns else np.nan for m in models]
        ax.bar(
            x + (i - 1) * width,
            vals,
            width=width,
            yerr=err,
            capsize=2,
            label=setting,
            color=SETTING_COLORS[setting],
            edgecolor="black",
            linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.35, 1.02)


def plot_negative_sampling_comparison(metrics: pd.DataFrame, path: Path):
    apply_style()
    models = ["PA", "CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    settings = ["standard", "degree_corrected", "degree_matched"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = metrics[(metrics["dataset"] == dataset) & (metrics["setting"].isin(settings)) & (metrics["model"].isin(models))]
        _grouped_auc_bars(ax, sub, models, settings)
        ax.set_title(dataset)
    axes[1].legend(frameon=False)
    _save(fig, path)


def plot_hard_negatives(metrics: pd.DataFrame, path: Path):
    apply_style()
    models = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    settings = ["standard", "hard_cn", "hard_path"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = metrics[(metrics["dataset"] == dataset) & (metrics["setting"].isin(settings)) & (metrics["model"].isin(models))]
        _grouped_auc_bars(ax, sub, models, settings)
        ax.set_title(dataset)
    axes[1].legend(frameon=False)
    _save(fig, path)


def plot_score_distributions(dist: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharey=False)
    models = ["PA", "GAE-dot", "Refined-GAE-adapted"]
    for r, dataset in enumerate(("Facebook", "LastFM")):
        for c, model in enumerate(models):
            ax = axes[r, c]
            sub = dist[(dist["dataset"] == dataset) & (dist["model"] == model) & (dist["setting"] == "degree_corrected")]
            if sub.empty:
                continue
            means = sub.groupby("label")["mean"].mean()
            ax.bar(["negative", "positive"], [means.get("negative", np.nan), means.get("positive", np.nan)], color=[PALETTE["red_strong"], PALETTE["blue_main"]])
            ax.set_title(f"{dataset} / {model}")
            ax.set_ylabel("Mean DC score")
    _save(fig, path)


def plot_embedding_norm(corr: pd.DataFrame, path: Path):
    apply_style()
    sub = corr[corr["setting"] == "embedding"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = []
    vals = []
    for dataset in ("Facebook", "LastFM"):
        for model in ("GAE", "Refined-GAE-adapted", "node2vec"):
            row = sub[(sub["dataset"] == dataset) & (sub["model"] == model)]
            labels.append(f"{dataset}\n{model}")
            vals.append(float(row["spearman"].mean()) if not row.empty else np.nan)
    ax.bar(np.arange(len(labels)), vals, color=PALETTE["blue_main"])
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Spearman(norm, degree)")
    ax.set_title("Embedding norm vs structure-graph degree")
    _save(fig, path)


def plot_train_test_matrix(matrix: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    for ax, dataset, model in zip(
        axes.ravel(),
        ("Facebook", "Facebook", "LastFM", "LastFM"),
        ("GAE-dot", "Refined-GAE-adapted", "GAE-dot", "Refined-GAE-adapted"),
    ):
        sub = matrix[(matrix["dataset"] == dataset) & (matrix["model"] == model)]
        if sub.empty:
            ax.set_title(f"{dataset} / {model}")
            continue
        pivot = sub.groupby(["training_sampling", "setting"])["auc"].mean().unstack()
        row_order = [name for name in ("standard", "degree_corrected", "degree_matched") if name in pivot.index]
        col_order = [name for name in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path") if name in pivot.columns]
        pivot = pivot.loc[row_order, col_order]
        im = ax.imshow(pivot.to_numpy(), vmin=0.4, vmax=1.0, cmap="Blues")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"{dataset} / {model}")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(j, i, f"{pivot.to_numpy()[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03, pad=0.04)
    fig.subplots_adjust(right=0.90, wspace=0.35, hspace=0.45)
    _save(fig, path, tight=False)


def plot_factorial(ablation: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    variants = ["OCN-Base", "OCN-Orth", "OCN-normalizedCN", "Full-OCN"]
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = ablation[(ablation["dataset"] == dataset) & (ablation["setting"] == "standard")]
        means = sub.groupby("model")["auc"].mean()
        vals = [means.get(v, np.nan) for v in variants]
        ax.bar(
            variants,
            vals,
            color=[METHOD_COLORS.get(v, PALETTE["blue_main"]) for v in variants],
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_title(dataset)
        ax.set_ylabel("Standard ROC-AUC")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0.4, 1.02)
    _save(fig, path)


def plot_component_effects(effects: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    names = ["delta_O_given_N0", "delta_O_given_N1", "delta_N_given_O0", "delta_N_given_O1", "interaction"]
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = effects[(effects["dataset"] == dataset) & (effects["setting"] == "standard")]
        means = [sub[name].mean() if name in sub.columns else np.nan for name in names]
        ax.bar(names, means, color=PALETTE["teal"], edgecolor="black", linewidth=0.6)
        ax.axhline(0, color="#767676", linewidth=1)
        ax.set_title(dataset)
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("Paired AUC difference")
    _save(fig, path)


def plot_fusion_gain(gains: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = gains[(gains["dataset"] == dataset) & (gains["setting"].isin(["standard", "degree_matched", "hard_cn"]))]
        means = sub.groupby(["embedding", "setting"])["delta_embedding_given_struct"].mean().unstack()
        means.plot(kind="bar", ax=ax)
        ax.axhline(0, color="#767676", linewidth=1)
        ax.set_title(dataset)
        ax.set_ylabel("AUC(Struct+Emb) - AUC(Struct)")
        ax.tick_params(axis="x", rotation=20)
    _save(fig, path)


def plot_auc_heatmaps(cells: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    groups = ["CN=0", "CN=1-2", "CN>=3"]
    panels = [
        ("Facebook", "standard", "CN"),
        ("Facebook", "standard", "OCN"),
        ("LastFM", "standard", "node2vec"),
        ("LastFM", "DM", "node2vec"),
    ]
    for ax, (dataset, setting, model) in zip(axes.ravel(), panels):
        setting_key = "degree_matched" if setting == "DM" else setting
        sub = cells[(cells["dataset"] == dataset) & (cells["setting"] == setting_key) & (cells["model"] == model)]
        mat = np.full((3, 3), np.nan)
        for i, pg in enumerate(groups):
            for j, ng in enumerate(groups):
                cell = sub[(sub["pos_group"] == pg) & (sub["neg_group"] == ng)]
                if cell.empty:
                    continue
                if float(cell["n_pos"].mean()) < 10 or float(cell["n_neg"].mean()) < 10:
                    continue
                vals = cell["auc"]
                mat[i, j] = float(vals.mean()) if len(vals) else np.nan
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_xticks(range(3))
        ax.set_xticklabels(groups)
        ax.set_yticks(range(3))
        ax.set_yticklabels(groups)
        ax.set_xlabel("Negative CN group")
        ax.set_ylabel("Positive CN group")
        ax.set_title(f"{dataset} {setting} {model}")
        for i in range(3):
            for j in range(3):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
                else:
                    ax.text(j, i, "NA", ha="center", va="center", fontsize=8, color="#767676")
    fig.subplots_adjust(right=0.86, wspace=0.38, hspace=0.42)
    cax = fig.add_axes([0.88, 0.18, 0.02, 0.64])
    fig.colorbar(im, cax=cax)
    _save(fig, path, tight=False)


def plot_within_between(summary: pd.DataFrame, path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, dataset in zip(axes, ("Facebook", "LastFM")):
        sub = summary[(summary["dataset"] == dataset) & (summary["setting"] == "standard")]
        means = sub.groupby("model")[["within_excess", "between_excess"]].mean()
        means.plot(kind="bar", ax=ax)
        ax.set_title(dataset)
        ax.set_ylabel("Excess AUC contribution")
        ax.tick_params(axis="x", rotation=25)
    _save(fig, path)
