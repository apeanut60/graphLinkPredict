"""Publication-style figures for the phase-1 v2 report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import COMMUNITY_GROUPS, METHOD_COLORS, MODELS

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
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax, matrix, row_labels, col_labels, title, vmin, vmax, cmap, fmt):
    data = np.array(matrix, dtype=float)
    masked = np.ma.masked_invalid(data)
    image = ax.imshow(masked, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_title(title)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            text = "NA" if not np.isfinite(value) else format(value, fmt)
            color = "white" if np.isfinite(value) and value > (vmin + vmax) / 2 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7)
    return image


def plot_degree_bias_performance(summary: pd.DataFrame, out_path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6), sharex=True)
    x = np.arange(len(MODELS))
    width = 0.38
    for ax, metric, ylabel in ((axes[0], "auc", "ROC-AUC"), (axes[1], "ap", "Average Precision")):
        std = summary[summary.setting == "standard"].set_index("model").reindex(MODELS)
        deg = summary[summary.setting == "degree_corrected"].set_index("model").reindex(MODELS)
        ax.bar(x - width / 2, std[f"{metric}_mean"], width, yerr=std[f"{metric}_std"].fillna(0), capsize=2,
               color=PALETTE["blue_main"], edgecolor="black", linewidth=0.5, label="Standard")
        ax.bar(x + width / 2, deg[f"{metric}_mean"], width, yerr=deg[f"{metric}_std"].fillna(0), capsize=2,
               color=PALETTE["red_strong"], edgecolor="black", linewidth=0.5, label="Degree-corrected")
        ax.set_xticks(x, MODELS, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ymin = min(0.45, float(np.nanmin([std[f"{metric}_mean"].min(), deg[f"{metric}_mean"].min()])) - 0.05)
        ax.set_ylim(max(0.0, ymin), 1.05)
        ax.legend(frameon=False)
    fig.suptitle("Paired Standard vs Degree-corrected evaluation", y=1.02)
    _save(fig, out_path)


def plot_degree_bias_delta(delta: pd.DataFrame, out_path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    table = delta.set_index("model").reindex(MODELS)
    colors = [METHOD_COLORS[m] for m in MODELS]
    ax.bar(np.arange(len(MODELS)), table["auc_delta_mean"], yerr=table["auc_delta_std"].fillna(0),
           capsize=2, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(np.arange(len(MODELS)), MODELS, rotation=45, ha="right")
    ax.set_ylabel("Δ ROC-AUC  (Degree-corrected − Standard)")
    ax.set_title("AUC change after degree-corrected negative sampling")
    _save(fig, out_path)


def plot_cn_group_performance(metrics: pd.DataFrame, counts: pd.DataFrame, out_path: Path):
    apply_style()
    groups = ["CN=0", "CN=1-2", "CN>=3"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 7.2))
    count_map = counts.groupby("group")[["n_pos", "n_neg"]].mean()
    col_labels = [f"{g}\n+{count_map.loc[g, 'n_pos']:.0f} / −{count_map.loc[g, 'n_neg']:.0f}" for g in groups]
    for ax, metric, title in ((axes[0], "auc_mean", "ROC-AUC by train-graph CN"),
                              (axes[1], "ap_mean", "Average Precision by train-graph CN")):
        pivot = metrics.pivot(index="model", columns="group", values=metric).reindex(index=MODELS, columns=groups)
        image = _heatmap(ax, pivot.to_numpy(), MODELS, col_labels, title, 0.0, 1.0, "Blues", ".3f")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, out_path)


def plot_cn_community_heatmap(cross: pd.DataFrame, out_path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    cn_groups = ["CN=0", "CN=1-2", "CN>=3"]
    count_mat = np.zeros((2, 3))
    rate_mat = np.zeros((2, 3))
    for i, comm in enumerate(COMMUNITY_GROUPS):
        for j, cn in enumerate(cn_groups):
            part = cross[(cross.community == comm) & (cross.cn_group == cn)]
            count_mat[i, j] = part["n_total"].mean()
            rate_mat[i, j] = part["pos_rate"].mean()
    img0 = _heatmap(axes[0], count_mat, ["Intra-community", "Inter-community"], cn_groups,
                    "Mean candidate count", 0, max(1.0, float(count_mat.max())), "YlGnBu", ".0f")
    img1 = _heatmap(axes[1], rate_mat, ["Intra-community", "Inter-community"], cn_groups,
                    "Mean positive rate", 0.0, 1.0, "Blues", ".3f")
    fig.colorbar(img0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(img1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle("CN × Louvain community on Standard candidates", y=1.02)
    _save(fig, out_path)


def plot_topk_performance(metrics: pd.DataFrame, out_path: Path):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.2), sharex=True)
    settings = [("standard", "Standard"), ("degree_corrected", "Degree-corrected")]
    ks = sorted(metrics.k_requested.unique())
    x = np.arange(len(MODELS))
    width = 0.25
    for row, (setting, title) in enumerate(settings):
        part = metrics[metrics.setting == setting]
        for col, metric in enumerate(("precision", "recall")):
            ax = axes[row, col]
            for i, k in enumerate(ks):
                sub = part[part.k_requested == k].groupby("model")[metric].mean().reindex(MODELS)
                ax.bar(x + (i - 1) * width, sub.to_numpy(), width, label=f"K={k}", edgecolor="black", linewidth=0.4)
            ax.set_title(f"{title} {metric}@K")
            ax.set_xticks(x, MODELS, rotation=45, ha="right")
            ax.set_ylim(0, 1.05)
            if row == 0 and col == 1:
                ax.legend(frameon=False)
    _save(fig, out_path)


def plot_topk_overlap_heatmap(overlap: pd.DataFrame, out_path: Path, setting: str, k: int):
    apply_style()
    part = overlap[(overlap.setting == setting) & (overlap.k_requested == k)]
    matrix = part.groupby(["model_a", "model_b"])["overlap"].mean().unstack("model_b").reindex(index=MODELS, columns=MODELS)
    fig, ax = plt.subplots(figsize=(10.8, 9.2))
    image = _heatmap(ax, matrix.to_numpy(), MODELS, MODELS, f"{setting} Overlap@{k}", 0.0, 1.0, "YlGnBu", ".2f")
    ax.tick_params(axis="x", rotation=45)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, out_path)
