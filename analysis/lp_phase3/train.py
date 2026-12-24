"""Phase-3 retraining: unified OCN validation, train-negative controls, factorial ablation, seed extension."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lp_analysis.community import detect_communities
from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_analysis.models import train_gae
from lp_phase2.data import load_dataset
from lp_v2.config import NODE2VEC_TRIALS, OCN_TRIALS, REFINED_TRIALS
from lp_v2.legacy import fit_legacy, save_legacy_checkpoint
from lp_v2.node2vec import fit_node2vec
from lp_v2.ocn import fit_ocn
from lp_v2.refined_gae import fit_refined_gae

from .candidates import load_frozen
from .config import OCN_VARIANTS, PHASE3_ROOT
from .load import phase3_seed_dir


def _select_trial(trials, fit_fn, split, label: str):
    records = []
    best = None
    best_auc = -1.0
    for i, trial in enumerate(trials):
        t0 = time.perf_counter()
        model = fit_fn(split, trial)
        elapsed = time.perf_counter() - t0
        records.append({"trial": i, "val_auc": model.val_auc, "seconds": elapsed, **trial, "checkpoint_id": model.checkpoint_id})
        print(f"  [{label}] trial {i} val_auc={model.val_auc:.4f} time={elapsed:.1f}s {trial}", flush=True)
        if model.val_auc > best_auc:
            best_auc = model.val_auc
            best = model
    return best, records


def retrain_ocn_final(
    dataset: str,
    seed: int,
    variant: str = "full",
    hiddim: int | None = None,
    device: str = "cpu",
    checkpoint_name: str | None = None,
):
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    frozen = load_frozen(dataset, seed)
    val_union = frozen["payload"]["val_union"]
    seed_dir = phase3_seed_dir(dataset, seed)
    trials = [{**cfg, "variant": variant} for cfg in OCN_TRIALS]
    if hiddim is not None:
        trials = [cfg for cfg in trials if int(cfg["hiddim"]) == int(hiddim)]
        if not trials:
            trials = [{**OCN_TRIALS[0], "hiddim": hiddim, "variant": variant}]
    best, records = _select_trial(
        trials,
        lambda s, cfg: fit_ocn(s, cfg, device=device, val_union_pairs=val_union),
        split,
        f"OCN-{variant}",
    )
    if checkpoint_name is None:
        name = "ocn.pt" if variant == "full" else f"ocn_{variant}.pt"
    else:
        name = checkpoint_name
    best.save_checkpoint(seed_dir / name)
    pd.DataFrame(records).to_csv(seed_dir / f"{name.replace('.pt', '')}_trials.csv", index=False)
    return best, records


def train_negative_controls(dataset: str, seed: int, device: str = "cpu"):
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    frozen = load_frozen(dataset, seed)
    payload = frozen["payload"]
    seed_dir = phase3_seed_dir(dataset, seed) / "train_neg_controls"
    seed_dir.mkdir(parents=True, exist_ok=True)
    configs = {
        "standard": split,
        "degree_corrected": replace(split, train_neg=payload["train_dc_neg"]),
        "degree_matched": replace(
            split,
            train_pos=payload["train_dm_pos"] if len(payload["train_dm_pos"]) else split.train_pos,
            train_neg=payload["train_dm_neg"] if len(payload["train_dm_neg"]) else split.train_neg,
        ),
    }
    refined_cfg = REFINED_TRIALS[0]
    rows = []
    for sampling, split_use in configs.items():
        t0 = time.perf_counter()
        gae_emb, epoch, val_auc, state = train_gae(split_use, device=device)
        gae_seconds = time.perf_counter() - t0
        np.savez_compressed(seed_dir / f"gae_{sampling}.npz", emb=gae_emb, epoch=epoch, val_auc=val_auc)
        t0 = time.perf_counter()
        refined = fit_refined_gae(split_use, refined_cfg, device=device)
        refined_seconds = time.perf_counter() - t0
        refined.save_checkpoint(seed_dir / f"refined_{sampling}.pt")
        rows.append(
            {
                "dataset": dataset,
                "split_seed": seed,
                "training_sampling": sampling,
                "gae_val_auc": val_auc,
                "gae_epoch": epoch,
                "gae_seconds": gae_seconds,
                "refined_val_auc": refined.val_auc,
                "refined_epoch": refined.best_epoch,
                "refined_seconds": refined_seconds,
                "n_train_pos": int(len(split_use.train_pos)),
                "n_train_neg": int(len(split_use.train_neg)),
            }
        )
        print(
            f"  [train-neg {dataset} {seed} {sampling}] GAE val={val_auc:.4f} Refined val={refined.val_auc:.4f}",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(seed_dir / "train_control_meta.csv", index=False)
    return frame


def train_seed_extension(dataset: str, seed: int, device: str = "cpu"):
    data = load_dataset(dataset)
    split = split_edges(data["n_nodes"], data["edges"], seed)
    features = StructuralFeatures(split.adjacency)
    frozen = load_frozen(dataset, seed)
    seed_dir = phase3_seed_dir(dataset, seed)
    np.savez_compressed(
        seed_dir / "split.npz",
        structure_edges=split.structure_edges,
        train_pos=split.train_pos,
        train_neg=split.train_neg,
        val_pos=split.val_pos,
        val_neg=split.val_neg,
        test_pos=split.test_pos,
        test_neg=split.test_neg,
        degrees=split.degrees,
    )
    t0 = time.perf_counter()
    legacy = fit_legacy(split, features, device=device)
    save_legacy_checkpoint(legacy, seed_dir / "legacy.pkl")
    legacy_seconds = time.perf_counter() - t0
    print(f"  legacy {legacy_seconds:.1f}s", flush=True)

    t0 = time.perf_counter()
    best_n2v, n2v_records = _select_trial(NODE2VEC_TRIALS, lambda s, cfg: fit_node2vec(s, cfg), split, "node2vec")
    best_n2v.save_checkpoint(seed_dir / "node2vec.pkl")
    pd.DataFrame(n2v_records).to_csv(seed_dir / "node2vec_trials.csv", index=False)
    n2v_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    best_ref, ref_records = _select_trial(
        REFINED_TRIALS, lambda s, cfg: fit_refined_gae(s, cfg, device=device), split, "Refined-GAE-adapted"
    )
    best_ref.save_checkpoint(seed_dir / "refined_gae.pt")
    pd.DataFrame(ref_records).to_csv(seed_dir / "refined_trials.csv", index=False)
    ref_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    best_ocn, ocn_records = retrain_ocn_final(dataset, seed, variant="full", device=device)
    ocn_seconds = time.perf_counter() - t0

    labels, comm_stats = detect_communities(split.n_nodes, split.structure_edges, seed)
    np.save(seed_dir / "louvain_labels.npy", labels)
    (seed_dir / "community_stats.json").write_text(json.dumps(comm_stats, indent=2))
    meta = {
        "dataset": dataset,
        "seed": seed,
        "legacy_seconds": legacy_seconds,
        "node2vec_seconds": n2v_seconds,
        "refined_seconds": ref_seconds,
        "ocn_seconds": ocn_seconds,
        "ocn_val_auc": best_ocn.val_auc,
        "ocn_config": best_ocn.config,
    }
    (seed_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def train_factorial(dataset: str, seed: int, hiddim: int, device: str = "cpu"):
    rows = []
    for name, variant in OCN_VARIANTS.items():
        t0 = time.perf_counter()
        ckpt = "ocn_full.pt" if variant == "full" else f"ocn_{variant}.pt"
        model, records = retrain_ocn_final(
            dataset, seed, variant=variant, hiddim=hiddim, device=device, checkpoint_name=ckpt
        )
        rows.append(
            {
                "dataset": dataset,
                "split_seed": seed,
                "variant_name": name,
                "variant": variant,
                "hiddim": hiddim,
                "val_auc": model.val_auc,
                "seconds": time.perf_counter() - t0,
                "checkpoint_id": model.checkpoint_id,
            }
        )
    return pd.DataFrame(rows)
