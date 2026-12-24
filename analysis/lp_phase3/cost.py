"""Collect compute-cost evidence from training logs and a short inference timing pass."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lp_v2.ocn import OCNModel, count_parameters

from .candidates import load_frozen
from .config import ALL_SEEDS, ORIGINAL_SEEDS, PHASE1_V2_ROOT, PHASE2_ROOT, PHASE3_ROOT
from .evaluate import setting_candidates
from .load import historical_seed_dir, load_historical_models, load_split_bundle, phase3_seed_dir
from .ocn_context import score_in_context


def _read_json(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return {}


def collect_training_cost() -> pd.DataFrame:
    rows = []
    factorial = PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_train_meta.csv"
    if factorial.exists():
        frame = pd.read_csv(factorial)
        for rec in frame.to_dict("records"):
            rows.append(
                {
                    "dataset": rec["dataset"],
                    "split_seed": rec["split_seed"],
                    "model": rec["variant_name"],
                    "stage": "train",
                    "seconds": rec["seconds"],
                    "parameters": np.nan,
                    "hiddim": rec["hiddim"],
                    "source": "ocn_factorial_train_meta.csv",
                }
            )
    control = PHASE3_ROOT / "refined_gae_diagnostics" / "train_control_meta.csv"
    if control.exists():
        frame = pd.read_csv(control)
        for rec in frame.to_dict("records"):
            rows.append(
                {
                    "dataset": rec["dataset"],
                    "split_seed": rec["split_seed"],
                    "model": "GAE-dot-train-control",
                    "stage": "train",
                    "seconds": rec["gae_seconds"],
                    "parameters": np.nan,
                    "hiddim": np.nan,
                    "source": "train_control_meta.csv",
                    "training_sampling": rec["training_sampling"],
                }
            )
            rows.append(
                {
                    "dataset": rec["dataset"],
                    "split_seed": rec["split_seed"],
                    "model": "Refined-GAE-adapted-train-control",
                    "stage": "train",
                    "seconds": rec["refined_seconds"],
                    "parameters": np.nan,
                    "hiddim": np.nan,
                    "source": "train_control_meta.csv",
                    "training_sampling": rec["training_sampling"],
                }
            )
    for dataset in ("Facebook", "LastFM"):
        for seed in ALL_SEEDS:
            meta_path = phase3_seed_dir(dataset, seed) / "train_meta.json"
            meta = _read_json(meta_path)
            if not meta:
                continue
            for model, key in (
                ("legacy-bundle", "legacy_seconds"),
                ("node2vec", "node2vec_seconds"),
                ("Refined-GAE-adapted", "refined_seconds"),
                ("OCN", "ocn_seconds"),
            ):
                if key in meta:
                    rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "model": model,
                            "stage": "train",
                            "seconds": meta[key],
                            "parameters": np.nan,
                            "hiddim": (meta.get("ocn_config") or {}).get("hiddim") if model == "OCN" else np.nan,
                            "source": str(meta_path.relative_to(PHASE3_ROOT)),
                        }
                    )
            for trial_name, model in (
                ("node2vec_trials.csv", "node2vec"),
                ("refined_trials.csv", "Refined-GAE-adapted"),
                ("ocn_trials.csv", "OCN"),
            ):
                trial_path = phase3_seed_dir(dataset, seed) / trial_name
                if trial_path.exists():
                    trials = pd.read_csv(trial_path)
                    rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "model": model,
                            "stage": "hyperparameter_search",
                            "seconds": float(trials["seconds"].sum()) if "seconds" in trials.columns else np.nan,
                            "parameters": np.nan,
                            "hiddim": np.nan,
                            "source": str(trial_path.relative_to(PHASE3_ROOT)),
                        }
                    )
    return pd.DataFrame(rows)


def measure_inference_cost(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            frozen = load_frozen(dataset, seed)
            cand = setting_candidates(split, frozen)
            pairs, _ = cand["standard"]
            context = cand["test_union"]
            models = load_historical_models(dataset, seed, split)
            t0 = time.perf_counter()
            _ = features.transform(pairs)
            feature_seconds = time.perf_counter() - t0
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "model": "structural-features",
                    "stage": "feature_compute",
                    "seconds": feature_seconds,
                    "n_pairs": int(len(pairs)),
                    "context_size": np.nan,
                    "parameters": 0,
                }
            )
            t0 = time.perf_counter()
            _ = models["node2vec"].predict(pairs)
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "model": "node2vec",
                    "stage": "inference",
                    "seconds": time.perf_counter() - t0,
                    "n_pairs": int(len(pairs)),
                    "context_size": np.nan,
                    "parameters": int(np.prod(models["node2vec"].embedding.shape)),
                }
            )
            t0 = time.perf_counter()
            _ = models["refined"].predict(pairs)
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "model": "Refined-GAE-adapted",
                    "stage": "inference",
                    "seconds": time.perf_counter() - t0,
                    "n_pairs": int(len(pairs)),
                    "context_size": np.nan,
                    "parameters": np.nan,
                }
            )
            ocn_path = phase3_seed_dir(dataset, seed) / "ocn.pt"
            ocn = OCNModel.load_checkpoint(ocn_path, split.adjacency) if ocn_path.exists() else models["ocn_historical"]
            t0 = time.perf_counter()
            _ = score_in_context(ocn, context, pairs)
            ocn_seconds = time.perf_counter() - t0
            net_params = int(count_parameters(ocn.n_nodes, ocn.config))
            rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "model": "OCN",
                    "stage": "inference_context_b",
                    "seconds": ocn_seconds,
                    "n_pairs": int(len(pairs)),
                    "context_size": int(len(context)),
                    "parameters": net_params,
                }
            )
            print(f"[cost] {dataset} seed={seed} OCN context_b {ocn_seconds:.2f}s size={len(context)}", flush=True)
    return pd.DataFrame(rows)


def write_compute_cost():
    train = collect_training_cost()
    infer = measure_inference_cost()
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "platform": platform.platform(),
        "ocn_context": "context_b",
        "note": "OCN inference includes high-order CN construction on the frozen candidate context, not only the neural forward pass.",
    }
    out = PHASE3_ROOT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(PHASE3_ROOT / "tables" / "compute_cost_training.csv", index=False)
    infer.to_csv(PHASE3_ROOT / "tables" / "compute_cost_inference.csv", index=False)
    summary_rows = []
    if not infer.empty:
        for (dataset, model, stage), group in infer.groupby(["dataset", "model", "stage"]):
            summary_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "stage": stage,
                    "seconds_mean": float(group["seconds"].mean()),
                    "seconds_std": float(group["seconds"].std(ddof=1)) if len(group) > 1 else np.nan,
                    "parameters": float(group["parameters"].dropna().mean()) if group["parameters"].notna().any() else np.nan,
                    "context_size_mean": float(group["context_size"].dropna().mean()) if group["context_size"].notna().any() else np.nan,
                    **env,
                }
            )
    factorial_cost = PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_cost.csv"
    if factorial_cost.exists():
        fact = pd.read_csv(factorial_cost)
        for (dataset, model), group in fact.groupby(["dataset", "model"]):
            summary_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "stage": "parameters_and_context",
                    "seconds_mean": np.nan,
                    "seconds_std": np.nan,
                    "parameters": float(group["parameters"].mean()),
                    "context_size_mean": float(group["context_size"].mean()),
                    **env,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "final_compute_cost.csv", index=False)
    (PHASE3_ROOT / "tables" / "compute_environment.json").write_text(json.dumps(env, indent=2))
    return summary
