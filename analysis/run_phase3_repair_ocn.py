"""Restore main OCN checkpoints after the factorial full retrain overwrote ocn.pt."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_phase3.config import ORIGINAL_SEEDS
from lp_phase3.load import phase3_seed_dir
from lp_phase3.train import retrain_ocn_final


def main():
    for dataset in ("Facebook", "LastFM"):
        for seed in ORIGINAL_SEEDS:
            seed_dir = phase3_seed_dir(dataset, seed)
            src = seed_dir / "ocn.pt"
            dst = seed_dir / "ocn_full.pt"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
            print(f"[repair] restore main OCN {dataset} seed={seed}", flush=True)
            retrain_ocn_final(dataset, seed, variant="full")


if __name__ == "__main__":
    main()
