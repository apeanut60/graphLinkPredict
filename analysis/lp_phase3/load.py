"""Load historical and phase-3 checkpoints without touching earlier result trees."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_phase2.data import load_dataset
from lp_v2.legacy import load_legacy_checkpoint
from lp_v2.node2vec import Node2VecModel
from lp_v2.ocn import OCNModel
from lp_v2.refined_gae import RefinedGAEModel

from .config import PHASE1_V2_ROOT, PHASE2_ROOT, PHASE3_ROOT


def historical_seed_dir(dataset: str, seed: int) -> Path:
    if dataset == "Facebook":
        return PHASE1_V2_ROOT / "checkpoints" / f"seed_{seed}"
    return PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}"


def phase3_seed_dir(dataset: str, seed: int) -> Path:
    path = PHASE3_ROOT / "checkpoints" / dataset / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_split_bundle(dataset: str, seed: int):
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    features = StructuralFeatures(split.adjacency)
    return data, split, features


def load_historical_models(dataset: str, seed: int, split, device: str = "cpu") -> dict:
    seed_dir = historical_seed_dir(dataset, seed)
    models = {
        "legacy": load_legacy_checkpoint(seed_dir / "legacy.pkl"),
        "node2vec": Node2VecModel.load_checkpoint(seed_dir / "node2vec.pkl"),
        "refined": RefinedGAEModel.load_checkpoint(seed_dir / "refined_gae.pt", split.adjacency, device=device),
        "ocn_historical": OCNModel.load_checkpoint(seed_dir / "ocn.pt", split.adjacency, device=device),
    }
    labels_path = seed_dir / "louvain_labels.npy"
    if not labels_path.exists() and dataset == "Facebook":
        labels_path = PHASE2_ROOT / "checkpoints" / "Facebook" / f"seed_{seed}" / "louvain_labels.npy"
    models["communities"] = np.load(labels_path) if labels_path.exists() else None
    ablation_root = PHASE2_ROOT / "checkpoints" / dataset / f"seed_{seed}" / "ablation"
    if not ablation_root.exists() and dataset == "Facebook":
        ablation_root = PHASE2_ROOT / "checkpoints" / "Facebook" / f"seed_{seed}" / "ablation"
    if (ablation_root / "orth.pt").exists():
        models["ocn_orth_historical"] = OCNModel.load_checkpoint(ablation_root / "orth.pt", split.adjacency, device=device)
    if (ablation_root / "normalized.pt").exists():
        models["ocn_normalized_historical"] = OCNModel.load_checkpoint(
            ablation_root / "normalized.pt", split.adjacency, device=device
        )
    return models


def load_phase3_ocn(dataset: str, seed: int, split, device: str = "cpu", name: str = "ocn.pt") -> OCNModel:
    path = phase3_seed_dir(dataset, seed) / name
    return OCNModel.load_checkpoint(path, split.adjacency, device=device)
