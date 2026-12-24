"""Shared helpers for the Stage-1 independent audit."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "analysis"
AUDIT = ANALYSIS / "final_audit"
PHASE1 = ANALYSIS / "phase1_v2"
PHASE2 = ANALYSIS / "phase2"
PHASE3 = ANALYSIS / "phase3"

if str(ANALYSIS) not in sys.path:
    sys.path.insert(0, str(ANALYSIS))

DATASETS = ("Facebook", "LastFM")
SEEDS = (42, 66, 328, 123, 2026)
ORIGINAL_SEEDS = (42, 66, 328)
SETTINGS = ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path")
MAIN_MODELS = [
    "PA",
    "CN",
    "RA",
    "L3",
    "L3-norm",
    "Katz",
    "SVD-LR",
    "node2vec",
    "GAE-dot",
    "GAE-LR",
    "Refined-GAE-adapted",
    "GAE+Struct",
    "Struct-LR",
    "OCN",
]
HARD_MODELS = [
    "PA",
    "CN",
    "RA",
    "L3-norm",
    "Katz",
    "node2vec",
    "GAE-dot",
    "Refined-GAE-adapted",
    "Struct-LR",
    "GAE+Struct",
    "OCN",
]
TOPK = (100, 500, 1000)
AUC_TOL = 1e-10
SUMMARY_TOL = 1e-8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, index=False)


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), np.nan
    return float(arr.mean()), float(arr.std(ddof=1))


def safe_auc_ap(labels, scores) -> tuple[float, float, int, int]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan, n_pos, n_neg
    return (
        float(roc_auc_score(labels, scores)),
        float(average_precision_score(labels, scores)),
        n_pos,
        n_neg,
    )


def pair_keys(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    edges = np.asarray(edges, dtype=np.int64)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    return lo * n_nodes + hi


def topk_indices(scores, sources, targets, k: int) -> tuple[np.ndarray, int]:
    scores = np.asarray(scores, dtype=float)
    sources = np.asarray(sources)
    targets = np.asarray(targets)
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=int), 0
    k_used = min(int(k), n)
    order = np.lexsort((targets, sources, -scores))
    return order[:k_used], k_used


def prediction_path(dataset: str, seed: int, setting: str) -> Path:
    return PHASE3 / "predictions" / dataset / f"seed_{seed}" / f"{setting}_context_b.csv.gz"


def candidate_dir(dataset: str, seed: int) -> Path:
    return PHASE3 / "negative_sampling" / "candidates" / dataset / f"seed_{seed}"


def historical_ckpt_dir(dataset: str, seed: int) -> Path:
    if seed in ORIGINAL_SEEDS:
        if dataset == "Facebook":
            return PHASE1 / "checkpoints" / f"seed_{seed}"
        return PHASE2 / "checkpoints" / "LastFM" / f"seed_{seed}"
    return PHASE3 / "checkpoints" / dataset / f"seed_{seed}"


def phase3_ckpt_dir(dataset: str, seed: int) -> Path:
    return PHASE3 / "checkpoints" / dataset / f"seed_{seed}"


def n_nodes_of(dataset: str) -> int:
    return 4039 if dataset == "Facebook" else 7624


def load_prediction(dataset: str, seed: int, setting: str) -> pd.DataFrame:
    path = prediction_path(dataset, seed, setting)
    return pd.read_csv(path)


def exists(path: Path) -> bool:
    return path.exists()
