"""Supplement Round-2 missingness results with absolute AUC, drops, and paired seed deltas."""

from __future__ import annotations

import pandas as pd

from .config import PHASE2_ROOT, PHASE3_ROOT


def summarize_phase2_missingness():
    missing = pd.read_csv(PHASE2_ROOT / "missingness" / "missingness_metrics.csv")
    full = pd.read_csv(PHASE2_ROOT / "tables" / "all_main_metrics.csv")
    structure = pd.read_csv(PHASE2_ROOT / "missingness" / "missingness_structure.csv")
    rows = []
    for rec in missing.itertuples(index=False):
        base = full[
            (full["dataset"] == rec.dataset)
            & (full["split_seed"] == rec.split_seed)
            & (full["setting"] == rec.setting)
            & (full["model"] == rec.model)
        ]
        full_auc = float(base["auc"].iloc[0]) if len(base) else float("nan")
        rows.append(
            {
                "dataset": rec.dataset,
                "split_seed": rec.split_seed,
                "setting": rec.setting,
                "condition": rec.condition,
                "model": rec.model,
                "missing_auc": rec.auc,
                "full_auc_phase2_protocol": full_auc,
                "auc_drop": full_auc - rec.auc,
                "protocol_note": "phase2_protocol_v3_auxiliary",
            }
        )
    frame = pd.DataFrame(rows)
    out = PHASE3_ROOT / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "missingness_absolute_and_drop.csv", index=False)
    structure.to_csv(out / "missingness_structure_phase2.csv", index=False)
    paired = (
        frame.groupby(["dataset", "setting", "condition", "model"])[["missing_auc", "auc_drop"]]
        .agg(["mean", "std", "min", "max"])
    )
    paired.to_csv(out / "missingness_paired_summary.csv")
    return frame
