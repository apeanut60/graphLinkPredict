"""Publication-style figures for the phase-1 report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import METHOD_COLORS, MODELS

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral": "#767676",
    "green": "#2E7D4F",
}


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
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


def empirical_ccdf(values: np.ndarray):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.array([]), np.array([])
    xs = np.sort(np.unique(values))
    ccdf = np.array([(values >= x).mean() for x in xs])
    return xs, ccdf


def plot_degree_distribution(endpoint_table: pd.DataFrame, out_path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    styles = [
        ("standard", 1, "Standard positive", PALETTE["blue_main"], "-"),
        ("standard", 0, "Standard negative", PALETTE["red_strong"], "-"),
        ("degree_corrected", 1, "Degree-corrected positive", PALETTE["teal"], "--"),
        ("degree_corrected", 0, "Degree-corrected negative", PALETTE["violet"], "--"),
    ]
    for setting, label, name, color, ls in styles:
        subset = endpoint_table[(endpoint_table.setting == setting) & (endpoint_table.label == label)]
        # Average seed-level CCDFs on a shared degree grid.
        seeds = sorted(subset.split_seed.unique())
        grid = np.arange(0, int(subset.degree.max()) + 1)
        curves = []
        for seed in seeds:
            deg = subset.loc[subset.split_seed == seed, "degree"].to_numpy()
            curves.append([(deg >= x).mean() for x in grid])
        mean_curve = np.mean(curves, axis=0)
        ax.plot(grid + 1, mean_curve, label=name, color=color, linestyle=ls, linewidth=2.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Train-graph endpoint degree + 1")
    ax.set_ylabel("CCDF  P(Degree ≥ x)")
    ax.set_title("Endpoint degree CCDF: Standard vs Degree-corrected")
    ax.legend(frameon=False)
    ax.set_ylim(1e-4, 1.05)
    _save(fig, out_path)


def plot_degree_bias_performance(summary: pd.DataFrame, out_path: Path):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharex=True)
    x = np.arange(len(MODELS))
    width = 0.38
    for ax, metric, ylabel in (
        (axes[0], "auc", "ROC-AUC"),
        (axes[1], "ap", "Average Precision"),
    ):
        std = summary[summary.setting == "standard"].set_index("model").reindex(MODELS)
        deg = summary[summary.setting == "degree_corrected"].set_index("model").reindex(MODELS)
        ax.bar(
            x - width / 2,
            std[f"{metric}_mean"],
            width,
            yerr=std[f"{metric}_std"].fillna(0),
            capsize=3,
            color=PALETTE["blue_main"],
            edgecolor="black",
            linewidth=0.6,
            label="Standard",
        )
        ax.bar(
            x + width / 2,
            deg[f"{metric}_mean"],
            width,
            yerr=deg[f"{metric}_std"].fillna(0),
            capsize=3,
            color=PALETTE["red_strong"],
            edgecolor="black",
            linewidth=0.6,
            label="Degree-corrected",
        )
        ax.set_xticks(x, MODELS, rotation=40, ha="right")
        ax.set_ylabel(ylabel)
        ymin = min(0.45, float(np.nanmin([std[f"{metric}_mean"].min(), deg[f"{metric}_mean"].min()])) - 0.05)
        ax.set_ylim(max(0.0, ymin), 1.05)
        ax.set_title(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Link prediction under Standard vs Degree-corrected negatives", y=1.02)
    _save(fig, out_path)


def plot_degree_bias_delta(delta: pd.DataFrame, out_path: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    table = delta.set_index("model").reindex(MODELS)
    colors = [METHOD_COLORS[m] for m in MODELS]
    bars = ax.bar(
        np.arange(len(MODELS)),
        table["auc_delta_mean"],
        yerr=table["auc_delta_std"].fillna(0),
        capsize=3,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
    )
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(np.arange(len(MODELS)), MODELS, rotation=40, ha="right")
    ax.set_ylabel("Δ ROC-AUC  (Degree-corrected − Standard)")
    ax.set_title("AUC change after degree-corrected negative sampling")
    span = float(np.nanmax(np.abs(table["auc_delta_mean"])))
    offset = 0.018 * max(span, 0.05)
    err = table["auc_delta_std"].fillna(0).to_numpy()
    for bar, value, sd in zip(bars, table["auc_delta_mean"], err):
        y = value - sd - offset if value < 0 else value + sd + offset
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{value:+.3f}",
            ha="center",
            va="top" if value < 0 else "bottom",
            fontsize=8,
        )
    ymin = float(np.nanmin(table["auc_delta_mean"] - table["auc_delta_std"].fillna(0)))
    ax.set_ylim(ymin - 0.04, 0.03)
    _save(fig, out_path)


def _heatmap(ax, matrix, row_labels, col_labels, title, cbar_label, vmin, vmax, cmap, fmt):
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
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
    return image


def plot_cn_group_performance(metrics: pd.DataFrame, counts: pd.DataFrame, out_path: Path):
    apply_style()
    groups = ["CN=0", "CN=1-2", "CN>=3"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    count_map = counts.groupby("group")[["n_pos", "n_neg"]].mean()
    col_labels = [
        f"{g}\n+{count_map.loc[g, 'n_pos']:.0f} / −{count_map.loc[g, 'n_neg']:.0f}" for g in groups
    ]
    for ax, metric, title in (
        (axes[0], "auc_mean", "ROC-AUC by train-graph CN"),
        (axes[1], "ap_mean", "Average Precision by train-graph CN"),
    ):
        pivot = metrics.pivot(index="model", columns="group", values=metric).reindex(index=MODELS, columns=groups)
        image = _heatmap(
            ax,
            pivot.to_numpy(),
            MODELS,
            col_labels,
            title,
            metric,
            0.0,
            1.0,
            "Blues",
            ".3f",
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Structural grouping uses train-graph common neighbors only", y=1.02)
    _save(fig, out_path)


def plot_community_group_performance(metrics: pd.DataFrame, counts: pd.DataFrame, out_path: Path):
    apply_style()
    groups = ["intra", "inter"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    count_map = counts.groupby("group")[["n_pos", "n_neg"]].mean()
    pretty = {"intra": "Intra-community", "inter": "Inter-community"}
    col_labels = [
        f"{pretty[g]}\n+{count_map.loc[g, 'n_pos']:.0f} / −{count_map.loc[g, 'n_neg']:.0f}" for g in groups
    ]
    for ax, metric, title in (
        (axes[0], "auc_mean", "ROC-AUC by Louvain community"),
        (axes[1], "ap_mean", "Average Precision by Louvain community"),
    ):
        pivot = metrics.pivot(index="model", columns="group", values=metric).reindex(index=MODELS, columns=groups)
        image = _heatmap(
            ax,
            pivot.to_numpy(),
            MODELS,
            col_labels,
            title,
            metric,
            0.0,
            1.0,
            "Blues",
            ".3f",
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Communities detected on the train graph only; labels are algorithmic", y=1.02)
    _save(fig, out_path)


def plot_prediction_overlap(overlap_mean: pd.DataFrame, out_path: Path, k_used: int):
    apply_style()
    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    matrix = overlap_mean.reindex(index=MODELS, columns=MODELS).to_numpy()
    image = _heatmap(
        ax,
        matrix,
        MODELS,
        MODELS,
        f"Top-{k_used} prediction overlap",
        f"Overlap@{k_used}",
        0.0,
        1.0,
        "YlGnBu",
        ".2f",
    )
    ax.tick_params(axis="x", rotation=40)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=f"Overlap@{k_used}")
    _save(fig, out_path)
