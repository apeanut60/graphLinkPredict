#!/usr/bin/env python3
"""Publication figures for the course report. Reads frozen CSVs only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
PHASE3 = ROOT / "analysis" / "phase3"
METRICS = ROOT / "analysis" / "final_audit" / "numerical_verification" / "recomputed_metrics.csv"
OUT = Path(__file__).resolve().parent
DELIVERY = ROOT / "latex-delivery" / "pic"

WIDTH = 5.65
SETTING_STYLE = {
    "standard": {"label": "Standard", "color": "#0F4D92", "marker": "o"},
    "degree_corrected": {"label": "DC", "color": "#42949E", "marker": "s"},
    "degree_matched": {"label": "DM", "color": "#B64342", "marker": "D"},
    "hard_cn": {"label": "Hard-CN", "color": "#9A4D8E", "marker": "^"},
    "hard_path": {"label": "Hard-Path", "color": "#3D8B4F", "marker": "v"},
}
DISPLAY = {"Refined-GAE-adapted": "Refined-GAE"}
CJK_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]


def apply_style() -> None:
    for path in CJK_CANDIDATES:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Songti SC",
                "STSong",
                "Hiragino Sans GB",
                "Heiti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "legend.frameon": False,
            "savefig.dpi": 300,
        }
    )


def display_name(name: str) -> str:
    return DISPLAY.get(name, name)


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DELIVERY.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    (DELIVERY / f"{stem}.pdf").write_bytes(pdf.read_bytes())
    (DELIVERY / f"{stem}.png").write_bytes(png.read_bytes())
    plt.close(fig)


def plot_decomposition() -> None:
    summary = pd.read_csv(PHASE3 / "auc_decomposition" / "auc_decomposition_summary.csv")
    models = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.55), sharex=True)
    y = np.arange(len(models))
    for ax, dataset, panel in zip(axes, ("Facebook", "LastFM"), ("(a) Facebook", "(b) LastFM")):
        sub = summary[(summary["dataset"] == dataset) & (summary["setting"] == "standard")]
        means = sub.groupby("model")[["within_excess", "between_excess"]].mean()
        within = [float(means.loc[m, "within_excess"]) for m in models]
        between = [float(means.loc[m, "between_excess"]) for m in models]
        ax.barh(
            y,
            within,
            color="#0F4D92",
            edgecolor="black",
            linewidth=0.4,
            hatch="///",
            label="组内贡献",
            height=0.62,
        )
        ax.barh(
            y,
            between,
            left=within,
            color="#E07A3D",
            edgecolor="black",
            linewidth=0.4,
            hatch="\\\\\\",
            label="跨组贡献",
            height=0.62,
        )
        for i, (w, b) in enumerate(zip(within, between)):
            ax.text(w + b + 0.008, i, f"{w:.3f}+{b:.3f}", va="center", ha="left", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels([display_name(m) for m in models])
        ax.set_title(panel)
        ax.set_xlabel("AUC 贡献（相对 0.5）")
        ax.set_xlim(0, 0.68)
        ax.set_ylim(len(models) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "auc_within_between_contribution")


def _dot_panel(ax, metrics, dataset, models, settings, xlim) -> None:
    sub = metrics[(metrics["dataset"] == dataset) & (metrics["model"].isin(models)) & (metrics["setting"].isin(settings))]
    y = np.arange(len(models))
    offsets = np.linspace(-0.22, 0.22, len(settings))
    for offset, setting in zip(offsets, settings):
        style = SETTING_STYLE[setting]
        means, stds = [], []
        for model in models:
            vals = sub[(sub["model"] == model) & (sub["setting"] == setting)]["auc"]
            means.append(float(vals.mean()))
            stds.append(float(vals.std(ddof=1)))
        ax.errorbar(
            means,
            y + offset,
            xerr=stds,
            fmt=style["marker"],
            color=style["color"],
            ecolor=style["color"],
            elinewidth=0.8,
            capsize=2,
            markersize=4.5,
            markeredgecolor="black",
            markeredgewidth=0.3,
            label=style["label"],
            linestyle="none",
        )
    ax.axvline(0.5, color="#767676", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(m) for m in models])
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel("ROC-AUC")
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)


def plot_degree() -> None:
    metrics = pd.read_csv(METRICS)
    models = ["PA", "CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    settings = ["standard", "degree_corrected", "degree_matched"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.85), sharex=True, sharey=True)
    for ax, dataset, panel in zip(axes, ("Facebook", "LastFM"), ("(a) Facebook", "(b) LastFM")):
        _dot_panel(ax, metrics, dataset, models, settings, (0.45, 1.02))
        ax.set_title(panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "negative_sampling_comparison")


def plot_hard() -> None:
    metrics = pd.read_csv(METRICS)
    models = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
    settings = ["standard", "hard_cn", "hard_path"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.85), sharex=True, sharey=True)
    for ax, dataset, panel in zip(axes, ("Facebook", "LastFM"), ("(a) Facebook", "(b) LastFM")):
        _dot_panel(ax, metrics, dataset, models, settings, (0.45, 1.02))
        ax.set_title(panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "hard_negative_comparison")


def plot_fusion() -> None:
    gains = pd.read_csv(PHASE3 / "feature_fusion" / "embedding_incremental_gain.csv")
    embeddings = ["node2vec", "GAE", "Refined-GAE-adapted"]
    settings = ["standard", "degree_matched", "hard_cn"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.55), sharey=True)
    y = np.arange(len(embeddings))
    offsets = np.linspace(-0.22, 0.22, len(settings))
    for ax, dataset, panel in zip(axes, ("Facebook", "LastFM"), ("(a) Facebook", "(b) LastFM")):
        sub = gains[(gains["dataset"] == dataset) & (gains["setting"].isin(settings))]
        for offset, setting in zip(offsets, settings):
            style = SETTING_STYLE[setting]
            means = [
                float(sub[(sub["embedding"] == emb) & (sub["setting"] == setting)]["delta_embedding_given_struct"].mean())
                for emb in embeddings
            ]
            ax.scatter(
                means,
                y + offset,
                marker=style["marker"],
                color=style["color"],
                s=28,
                edgecolors="black",
                linewidths=0.3,
                label=style["label"],
                zorder=3,
            )
            for mean, yy in zip(means, y + offset):
                ax.plot([0, mean], [yy, yy], color=style["color"], linewidth=0.8, zorder=2)
        ax.axvline(0, color="#4D4D4D", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([display_name(m) for m in embeddings])
        ax.set_ylim(len(embeddings) - 0.5, -0.5)
        ax.set_title(panel)
        ax.set_xlabel("融合模型减结构基线的 AUC")
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "embedding_incremental_gain")


def plot_ocn() -> None:
    ablation = pd.read_csv(PHASE3 / "ocn_factorial" / "ocn_factorial_ablation.csv")
    variants = ["OCN-Base", "OCN-Orth", "OCN-normalizedCN", "Full-OCN"]
    labels = ["均关闭", "仅正交化", "仅列归一化", "两项均开启"]
    markers = ["o", "s", "D", "^"]
    colors = ["#4D4D4D", "#0F4D92", "#B64342", "#1B9E77"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15))
    y = np.arange(len(variants))
    for ax, dataset, panel in zip(axes, ("Facebook", "LastFM"), ("(a) Facebook", "(b) LastFM")):
        sub = ablation[(ablation["dataset"] == dataset) & (ablation["setting"] == "standard")]
        means = [float(sub[sub["model"] == v]["auc"].mean()) for v in variants]
        span = max(means) - min(means)
        span = max(span, 0.001)
        for i, (mean, marker, color) in enumerate(zip(means, markers, colors)):
            ax.scatter([mean], [i], marker=marker, color=color, s=32, edgecolors="black", linewidths=0.3, zorder=3)
            ax.text(mean + span * 0.06, i, f"{mean:.4f}", ha="left", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_ylim(len(variants) - 0.45, -0.55)
        ax.set_title(panel)
        ax.set_xlabel("Standard ROC-AUC")
        ax.set_xlim(min(means) - span * 0.25, max(means) + span * 0.85)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        if dataset == "Facebook":
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
        else:
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    fig.tight_layout()
    save(fig, "ocn_factorial_ablation")


def main() -> None:
    apply_style()
    plot_decomposition()
    plot_degree()
    plot_hard()
    plot_fusion()
    plot_ocn()
    print(f"wrote publication figures to {OUT} and {DELIVERY}")


if __name__ == "__main__":
    main()
