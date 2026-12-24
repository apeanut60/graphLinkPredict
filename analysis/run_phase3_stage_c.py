"""Stage C: retrain OCN under the unified validation protocol, train-negative controls, and 2x2 ablation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import pandas as pd
import torch

from lp_phase3.config import ORIGINAL_SEEDS, PHASE3_ROOT
from lp_phase3.control_eval import evaluate_train_controls
from lp_phase3.train import retrain_ocn_final, train_factorial, train_negative_controls


def main():
    torch.set_num_threads(4)
    ocn_rows = []
    factorial_frames = []
    control_frames = []
    selected_hiddim = {}
    for dataset in ("Facebook", "LastFM"):
        for seed in ORIGINAL_SEEDS:
            print(f"[stage C] retrain OCN {dataset} seed={seed}", flush=True)
            model, records = retrain_ocn_final(dataset, seed, variant="full")
            hiddim = int(model.config["hiddim"])
            selected_hiddim[(dataset, seed)] = hiddim
            ocn_rows.append(
                {
                    "dataset": dataset,
                    "split_seed": seed,
                    "hiddim": hiddim,
                    "val_auc": model.val_auc,
                    "checkpoint_id": model.checkpoint_id,
                    "best_epoch": model.best_epoch,
                }
            )
            print(f"[stage C] train-neg controls {dataset} seed={seed}", flush=True)
            control_frames.append(train_negative_controls(dataset, seed))
            print(f"[stage C] factorial {dataset} seed={seed} hiddim={hiddim}", flush=True)
            factorial_frames.append(train_factorial(dataset, seed, hiddim=hiddim))
    (PHASE3_ROOT / "ocn_context").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ocn_rows).to_csv(PHASE3_ROOT / "ocn_context" / "ocn_final_selection.csv", index=False)
    pd.concat(control_frames, ignore_index=True).to_csv(
        PHASE3_ROOT / "refined_gae_diagnostics" / "train_control_meta.csv", index=False
    )
    pd.concat(factorial_frames, ignore_index=True).to_csv(
        PHASE3_ROOT / "ocn_factorial" / "ocn_factorial_train_meta.csv", index=False
    )
    evaluate_train_controls()
    (PHASE3_ROOT / "ocn_factorial").mkdir(parents=True, exist_ok=True)
    (PHASE3_ROOT / "run_stage_c_meta.json").write_text(json.dumps({"selected_hiddim": {f"{d}_{s}": h for (d, s), h in selected_hiddim.items()}}, indent=2))
    print("Stage C training complete", flush=True)


if __name__ == "__main__":
    main()
