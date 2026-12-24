"""Stage E: train and evaluate the frozen extra seeds 123 and 2026."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd
import torch

from lp_phase3.config import EXTRA_SEEDS, PHASE3_ROOT
from lp_phase3.seed_eval import evaluate_phase3_seed
from lp_phase3.train import train_seed_extension


def main():
    torch.set_num_threads(4)
    frames = []
    for dataset in ("Facebook", "LastFM"):
        for seed in EXTRA_SEEDS:
            print(f"[stage E] train {dataset} seed={seed}", flush=True)
            train_seed_extension(dataset, seed)
            print(f"[stage E] eval {dataset} seed={seed}", flush=True)
            frames.append(evaluate_phase3_seed(dataset, seed))
    metrics = pd.concat(frames, ignore_index=True)
    out = PHASE3_ROOT / "seed_extension"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "extra_seed_metrics.csv", index=False)
    print("Stage E complete", flush=True)


if __name__ == "__main__":
    main()
