"""Train LastFM seeds and rescore Facebook OCN under the phase-2 protocol."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd
import torch

from lp_phase2.config import DEFAULT_SEEDS, PHASE2_ROOT
from lp_phase2.data import load_dataset, split_quality
from lp_phase2.train_eval import evaluate_seed, rescore_facebook_seed, train_dataset_seed


def main():
    torch.set_num_threads(4)
    PHASE2_ROOT.mkdir(parents=True, exist_ok=True)
    (PHASE2_ROOT / "datasets").mkdir(parents=True, exist_ok=True)
    (PHASE2_ROOT / "tables").mkdir(parents=True, exist_ok=True)

    stats = []
    quality = []
    for name in ("Facebook", "LastFM"):
        dataset = load_dataset(name)
        stats.append(dataset["stats"])
        for seed in DEFAULT_SEEDS:
            quality.append(split_quality(dataset, seed))
    pd.DataFrame(stats).to_csv(PHASE2_ROOT / "datasets" / "dataset_statistics.csv", index=False)
    pd.DataFrame(quality).to_csv(PHASE2_ROOT / "datasets" / "split_quality.csv", index=False)
    print(pd.DataFrame(stats)[["dataset", "n_nodes_raw_unique", "n_undirected_edges", "n_isolates", "degree_mean", "average_clustering"]].to_string(index=False), flush=True)
    print(pd.DataFrame(quality).to_string(index=False), flush=True)

    fb_metrics = []
    for seed in DEFAULT_SEEDS:
        print(f"[Facebook rescore] seed={seed}", flush=True)
        fb_metrics.append(rescore_facebook_seed(seed))
    pd.concat(fb_metrics, ignore_index=True).to_csv(PHASE2_ROOT / "tables" / "facebook_rescored_metrics.csv", index=False)

    lastfm_metrics = []
    for seed in DEFAULT_SEEDS:
        print(f"[LastFM train] seed={seed}", flush=True)
        artifacts = train_dataset_seed("LastFM", seed, device="cpu", resume=True)
        _, _, metrics, _ = evaluate_seed("LastFM", seed, artifacts, ocn_protocol="union")
        lastfm_metrics.append(metrics)
        print(metrics.loc[metrics.setting == "standard", ["model", "auc", "ap"]].to_string(index=False), flush=True)
    pd.concat(lastfm_metrics, ignore_index=True).to_csv(PHASE2_ROOT / "tables" / "lastfm_metrics.csv", index=False)


if __name__ == "__main__":
    main()
