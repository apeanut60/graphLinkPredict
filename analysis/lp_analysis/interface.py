"""Unified per-edge prediction tables and metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_NAME, HISTORICAL_RESULTS, MODELS, SETTING_STANDARD
from .data import SplitData, pair_keys, stack_labeled


REQUIRED_COLUMNS = ["dataset", "split_seed", "model", "source", "target", "label", "score"]


def historical_standard_wide(seed: int) -> pd.DataFrame:
    path = HISTORICAL_RESULTS / f"scores_seed_{seed}.csv.gz"
    frame = pd.read_csv(path)
    standard = frame[frame.setting == "random"].copy()
    if standard.empty:
        raise FileNotFoundError(f"No historical Standard scores in {path}")
    standard = standard.rename(columns={"u": "source", "v": "target", "seed": "split_seed"})
    standard["source"] = standard["source"].astype(int)
    standard["target"] = standard["target"].astype(int)
    standard["label"] = standard["label"].astype(int)
    return standard.reset_index(drop=True)


def wide_to_long(wide: pd.DataFrame, setting: str, eval_seed: int, checkpoint_id: str) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        part = wide[["split_seed", "source", "target", "label", model]].copy()
        part = part.rename(columns={model: "score"})
        part["dataset"] = DATASET_NAME
        part["model"] = model
        part["setting"] = setting
        part["eval_seed"] = eval_seed
        part["checkpoint_id"] = checkpoint_id
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    return long[REQUIRED_COLUMNS + ["setting", "eval_seed", "checkpoint_id"]]


def assert_candidate_alignment(wide: pd.DataFrame, models: list[str] = MODELS) -> None:
    needed = ["source", "target", "label", *models]
    missing = [c for c in needed if c not in wide.columns]
    if missing:
        raise AssertionError(f"Score table missing columns: {missing}")
    if wide[["source", "target"]].duplicated().any():
        raise AssertionError("Duplicate candidate pairs in a single setting.")
    if not ((wide.source < wide.target).all()):
        raise AssertionError("Candidate pairs are not canonical undirected edges.")
    if not set(wide.label.unique()).issubset({0, 1}):
        raise AssertionError("Labels must be 0/1.")
    for model in models:
        if not np.isfinite(wide[model].to_numpy(dtype=float)).all():
            raise AssertionError(f"Non-finite scores for {model}")


def assert_split_integrity(split: SplitData, wide: pd.DataFrame) -> dict:
    full = set(map(int, pair_keys(split.full_edges, split.n_nodes)))
    structure = set(map(int, pair_keys(split.structure_edges, split.n_nodes)))
    pos = wide[wide.label == 1][["source", "target"]].to_numpy()
    neg = wide[wide.label == 0][["source", "target"]].to_numpy()
    pos_keys = set(map(int, pair_keys(pos, split.n_nodes)))
    neg_keys = set(map(int, pair_keys(neg, split.n_nodes)))
    reconstructed_pos = set(map(int, pair_keys(split.test_pos, split.n_nodes)))
    report = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "pos_neg_overlap": int(len(pos_keys & neg_keys)),
        "neg_in_full_edges": int(len(neg_keys & full)),
        "pos_missing_from_full_edges": int(len(pos_keys - full)),
        "pos_in_structure_graph": int(len(pos_keys & structure)),
        "neg_in_structure_graph": int(len(neg_keys & structure)),
        "positives_match_reconstructed_test": pos_keys == reconstructed_pos,
        "canonical_pairs": bool((wide.source < wide.target).all()),
    }
    problems = [k for k, v in report.items() if k.endswith(("overlap", "edges", "graph")) and isinstance(v, int) and v != 0]
    if report["pos_missing_from_full_edges"]:
        problems.append("pos_missing_from_full_edges")
    if not report["positives_match_reconstructed_test"]:
        problems.append("positives_match_reconstructed_test")
    if not report["canonical_pairs"]:
        problems.append("canonical_pairs")
    if problems:
        raise AssertionError(f"Split integrity failed: {problems} | {report}")
    return report


def save_split_artifacts(split: SplitData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "split.npz",
        structure_edges=split.structure_edges,
        train_pos=split.train_pos,
        train_neg=split.train_neg,
        val_pos=split.val_pos,
        val_neg=split.val_neg,
        test_pos=split.test_pos,
        test_neg=split.test_neg,
        degrees=split.degrees,
    )


def write_metadata(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def candidates_from_split_standard(split: SplitData):
    return stack_labeled(split.test_pos, split.test_neg)
