"""Retrain the original SVD-LR / GAE family and persist complete checkpoints."""

from __future__ import annotations

import pickle
from pathlib import Path

from lp_analysis.features import StructuralFeatures
from lp_analysis.models import FittedModels, fit_models, score_learned


def save_legacy_checkpoint(models: FittedModels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": models.seed,
        "svd_emb": models.svd_emb,
        "gae_emb": models.gae_emb,
        "gae_epoch": models.gae_epoch,
        "gae_val_auc": models.gae_val_auc,
        "svd_head": models.svd_head,
        "gae_lr_head": models.gae_lr_head,
        "fusion_head": models.fusion_head,
        "struct_head": models.struct_head,
        "gae_state": models.gae_state,
        "checkpoint_id": models.checkpoint_id.replace("refit_", "v2_"),
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_legacy_checkpoint(path: Path) -> FittedModels:
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    models = FittedModels(
        seed=payload["seed"],
        svd_emb=payload["svd_emb"],
        gae_emb=payload["gae_emb"],
        gae_epoch=payload["gae_epoch"],
        gae_val_auc=payload["gae_val_auc"],
        svd_head=payload["svd_head"],
        gae_lr_head=payload["gae_lr_head"],
        fusion_head=payload["fusion_head"],
        struct_head=payload["struct_head"],
        gae_state=payload.get("gae_state", {}),
    )
    return models


def fit_legacy(split, features: StructuralFeatures, device: str = "cpu") -> FittedModels:
    return fit_models(split, features, device=device)


def score_legacy(models: FittedModels, features: StructuralFeatures, edges):
    return score_learned(models, features, edges)
