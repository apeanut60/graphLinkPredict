"""A8: rerun existing tests, spot-check checkpoint reload, write environment manifest."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    AUDIT,
    DATASETS,
    ROOT,
    ensure_dir,
    historical_ckpt_dir,
    load_prediction,
    pair_keys,
    phase3_ckpt_dir,
    write_csv,
    write_json,
)
from lp_analysis.data import split_edges
from lp_analysis.features import StructuralFeatures
from lp_phase2.data import load_dataset
from lp_phase3.ocn_context import compute_context_stats, predict_with_frozen_stats
from lp_v2.legacy import load_legacy_checkpoint
from lp_v2.node2vec import Node2VecModel
from lp_v2.ocn import OCNModel
from lp_v2.refined_gae import RefinedGAEModel
from lp_analysis.models import score_learned


OUT = AUDIT / "repro"
PYTHON = sys.executable


def run_tests() -> dict:
    ensure_dir(OUT)
    test_files = [
        ROOT / "tests" / "test_phase1.py",
        ROOT / "tests" / "test_phase1_v2.py",
        ROOT / "tests" / "test_phase2.py",
        ROOT / "tests" / "test_phase3.py",
    ]
    results = []
    for path in test_files:
        proc = subprocess.run(
            [PYTHON, "-m", "unittest", str(path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        log_path = OUT / f"{path.stem}_unittest.log"
        log_path.write_text(proc.stdout + "\n" + proc.stderr)
        results.append(
            {
                "test_file": str(path.relative_to(ROOT)),
                "returncode": proc.returncode,
                "passed": proc.returncode == 0,
                "log": str(log_path.relative_to(AUDIT)),
            }
        )
    write_csv(OUT / "test_results.csv", pd.DataFrame(results))
    return {"all_passed": all(r["passed"] for r in results), "results": results}


def reload_checks() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        data = load_dataset(dataset)
        seed = 42
        split = split_edges(data["n_nodes"], data["edges"], seed)
        features = StructuralFeatures(split.adjacency)
        frame = load_prediction(dataset, seed, "standard")
        pairs = frame[["source", "target"]].to_numpy()
        hist = historical_ckpt_dir(dataset, seed)
        p3 = phase3_ckpt_dir(dataset, seed)

        node2vec = Node2VecModel.load_checkpoint(hist / "node2vec.pkl")
        n2v_scores = node2vec.predict(pairs)
        rows.append(_cmp(dataset, seed, "node2vec", n2v_scores, frame["node2vec"].to_numpy(), str(hist / "node2vec.pkl")))

        refined = RefinedGAEModel.load_checkpoint(hist / "refined_gae.pt", split.adjacency, device="cpu")
        ref_scores = refined.predict(pairs)
        rows.append(
            _cmp(dataset, seed, "Refined-GAE-adapted", ref_scores, frame["Refined-GAE-adapted"].to_numpy(), str(hist / "refined_gae.pt"))
        )

        legacy = load_legacy_checkpoint(hist / "legacy.pkl")
        learned = score_learned(legacy, features, pairs)
        rows.append(_cmp(dataset, seed, "GAE-dot", learned["GAE-dot"], frame["GAE-dot"].to_numpy(), str(hist / "legacy.pkl")))
        rows.append(_cmp(dataset, seed, "Struct-LR", learned["Struct-LR"], frame["Struct-LR"].to_numpy(), str(hist / "legacy.pkl")))

        ocn = OCNModel.load_checkpoint(p3 / "ocn.pt", split.adjacency, device="cpu")
        frozen = np.load(
            ROOT / "analysis" / "phase3" / "negative_sampling" / "candidates" / dataset / f"seed_{seed}" / "candidates.npz"
        )
        context = frozen["test_union"]
        stats = compute_context_stats(ocn, context)
        ctx_scores = predict_with_frozen_stats(ocn, context, stats, batch_size=0)
        mapping = {int(k): float(s) for k, s in zip(pair_keys(context, split.n_nodes), ctx_scores)}
        ocn_scores = np.array([mapping[int(k)] for k in pair_keys(pairs, split.n_nodes)], dtype=float)
        rows.append(_cmp(dataset, seed, "OCN", ocn_scores, frame["OCN"].to_numpy(), str(p3 / "ocn.pt")))
        print(f"reload {dataset} seed {seed}")
    frame = pd.DataFrame(rows)
    write_csv(OUT / "checkpoint_reload_spotcheck.csv", frame)
    return frame


def _cmp(dataset, seed, model, rescored, frozen, checkpoint) -> dict:
    rescored = np.asarray(rescored, dtype=float)
    frozen = np.asarray(frozen, dtype=float)
    diff = np.abs(rescored - frozen)
    return {
        "dataset": dataset,
        "seed": seed,
        "setting": "standard",
        "model": model,
        "checkpoint": checkpoint,
        "n": int(len(frozen)),
        "max_abs_diff": float(diff.max()) if len(diff) else np.nan,
        "mean_abs_diff": float(diff.mean()) if len(diff) else np.nan,
        "n_diff_gt_1e-5": int((diff > 1e-5).sum()) if len(diff) else 0,
        "note": "spot check only; not a claim that every checkpoint was reloaded",
    }


def environment_manifest() -> dict:
    import sklearn
    import scipy
    import networkx
    import torch

    git_commit = "unavailable"
    git_status = "not_a_git_repository"
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode == 0:
            git_commit = proc.stdout.strip()
            git_status = "ok"
    except FileNotFoundError:
        git_status = "git_not_installed"

    payload = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "networkx": networkx.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "conda_env": "linkPred",
        "git_commit": git_commit,
        "git_status": git_status,
        "entry_points": {
            "audit_scripts": "analysis/final_audit/scripts/",
            "phase3_predictions": "analysis/phase3/predictions/",
            "tests": "tests/test_phase1.py, tests/test_phase1_v2.py, tests/test_phase2.py, tests/test_phase3.py",
        },
        "retraining": False,
        "official_ocn_ran": False,
        "official_refined_gae_ran": False,
    }
    write_json(OUT / "environment_manifest.json", payload)
    return payload


def main() -> None:
    ensure_dir(OUT)
    tests = run_tests()
    reload = reload_checks()
    env = environment_manifest()
    payload = {
        "tests_all_passed": tests["all_passed"],
        "reload_max_abs_diff": float(reload["max_abs_diff"].max()) if len(reload) else np.nan,
        "reload_all_within_1e-5": bool((reload["max_abs_diff"] <= 1e-5).all()) if len(reload) else False,
        "git_commit": env["git_commit"],
        "spotcheck_only": True,
    }
    write_json(OUT / "repro_summary.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
