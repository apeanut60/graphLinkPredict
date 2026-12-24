"""Freeze Standard/DC/DM/Hard/validation candidates before any new test comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lp_analysis.data import pair_keys, split_edges, stack_labeled
from lp_analysis.features import StructuralFeatures
from lp_analysis.sampling import known_edge_keys, sample_degree_corrected_negatives
from lp_phase2.data import load_dataset
from lp_phase2.protocol import unique_union_pairs

from .config import (
    ALL_SEEDS,
    DM_SEED_OFFSET,
    HARD_CN_SEED_OFFSET,
    HARD_PATH_SEED_OFFSET,
    PHASE3_ROOT,
    REFERENCE_CONTEXT_SIZE,
    REFERENCE_REPLICATES,
    REFERENCE_SEED_OFFSET,
    TEST_DC_SEED_OFFSET,
    VAL_DC_SEED_OFFSET,
    VAL_DM_SEED_OFFSET,
)
from .sampling import (
    sample_degree_matched_negatives,
    sample_hard_negatives,
    sample_reference_nonedges,
)


def candidate_dir(dataset: str, seed: int) -> Path:
    path = PHASE3_ROOT / "negative_sampling" / "candidates" / dataset / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _hard_neg_array(queries: list[dict]) -> np.ndarray:
    rows = []
    for query in queries:
        for neg in query["negatives"]:
            rows.append((neg["neg_u"], neg["neg_v"]))
    if not rows:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(rows, dtype=np.int64)


def freeze_candidates(dataset_name: str, seed: int) -> dict:
    dataset = load_dataset(dataset_name)
    split = split_edges(dataset["n_nodes"], dataset["edges"], seed)
    features = StructuralFeatures(split.adjacency)
    known = known_edge_keys(split.full_edges, split.n_nodes)
    out = candidate_dir(dataset["name"], seed)

    dc_neg, dc_meta = sample_degree_corrected_negatives(
        split.degrees,
        n_needed=len(split.test_pos),
        forbidden_keys=known,
        rng=np.random.default_rng(TEST_DC_SEED_OFFSET + seed),
    )
    dm_pos, dm_neg, dm_records = sample_degree_matched_negatives(
        split.test_pos,
        split.degrees,
        known,
        np.random.default_rng(DM_SEED_OFFSET + seed),
    )
    val_dc_neg, val_dc_meta = sample_degree_corrected_negatives(
        split.degrees,
        n_needed=len(split.val_pos),
        forbidden_keys=known,
        rng=np.random.default_rng(VAL_DC_SEED_OFFSET + seed),
    )
    val_dm_pos, val_dm_neg, val_dm_records = sample_degree_matched_negatives(
        split.val_pos,
        split.degrees,
        known,
        np.random.default_rng(VAL_DM_SEED_OFFSET + seed),
    )
    train_dm_pos, train_dm_neg, train_dm_records = sample_degree_matched_negatives(
        split.train_pos,
        split.degrees,
        known,
        np.random.default_rng(22_000 + seed),
    )
    train_dc_neg, train_dc_meta = sample_degree_corrected_negatives(
        split.degrees,
        n_needed=len(split.train_pos),
        forbidden_keys=known,
        rng=np.random.default_rng(12_000 + seed),
    )
    hard_cn, hard_cn_meta = sample_hard_negatives(
        split.test_pos,
        split.degrees,
        features,
        split.structure_edges,
        known,
        np.random.default_rng(HARD_CN_SEED_OFFSET + seed),
        mode="cn",
    )
    hard_path, hard_path_meta = sample_hard_negatives(
        split.test_pos,
        split.degrees,
        features,
        split.structure_edges,
        known,
        np.random.default_rng(HARD_PATH_SEED_OFFSET + seed),
        mode="path",
    )
    hard_cn_neg = _hard_neg_array(hard_cn)
    hard_path_neg = _hard_neg_array(hard_path)

    std_pairs, std_labels = stack_labeled(split.test_pos, split.test_neg)
    dc_pairs, dc_labels = stack_labeled(split.test_pos, dc_neg)
    dm_pairs, dm_labels = stack_labeled(dm_pos, dm_neg)
    hard_cn_pairs, hard_cn_labels = stack_labeled(split.test_pos, _unique_pairs(hard_cn_neg, split.n_nodes))
    hard_path_pairs, hard_path_labels = stack_labeled(split.test_pos, _unique_pairs(hard_path_neg, split.n_nodes))

    val_std_pairs, val_std_labels = stack_labeled(split.val_pos, split.val_neg)
    val_dc_pairs, _ = stack_labeled(split.val_pos, val_dc_neg)
    val_dm_pairs, _ = stack_labeled(val_dm_pos, val_dm_neg)
    val_union = unique_union_pairs([val_std_pairs, val_dc_pairs, val_dm_pairs], split.n_nodes)
    test_union = unique_union_pairs(
        [std_pairs, dc_pairs, dm_pairs, hard_cn_pairs, hard_path_pairs],
        split.n_nodes,
    )
    context_a = unique_union_pairs([std_pairs, dc_pairs], split.n_nodes)

    references = {}
    for rep in REFERENCE_REPLICATES:
        references[f"ref_{rep}"] = sample_reference_nonedges(
            split.n_nodes,
            min(REFERENCE_CONTEXT_SIZE, max(1000, len(test_union))),
            known,
            np.random.default_rng(REFERENCE_SEED_OFFSET + seed + 1000 * rep),
        )

    np.savez_compressed(
        out / "candidates.npz",
        structure_edges=split.structure_edges,
        train_pos=split.train_pos,
        train_neg=split.train_neg,
        train_dc_neg=train_dc_neg,
        train_dm_pos=train_dm_pos,
        train_dm_neg=train_dm_neg,
        val_pos=split.val_pos,
        val_neg=split.val_neg,
        val_dc_neg=val_dc_neg,
        val_dm_pos=val_dm_pos,
        val_dm_neg=val_dm_neg,
        test_pos=split.test_pos,
        test_neg=split.test_neg,
        dc_neg=dc_neg,
        dm_pos=dm_pos,
        dm_neg=dm_neg,
        hard_cn_neg_unique=_unique_pairs(hard_cn_neg, split.n_nodes),
        hard_path_neg_unique=_unique_pairs(hard_path_neg, split.n_nodes),
        val_union=val_union,
        test_union=test_union,
        context_a=context_a,
        degrees=split.degrees,
        **references,
    )
    pd.DataFrame(dm_records).to_csv(out / "dm_match_records.csv", index=False)
    pd.DataFrame(val_dm_records).to_csv(out / "val_dm_match_records.csv", index=False)
    pd.DataFrame(train_dm_records).to_csv(out / "train_dm_match_records.csv", index=False)
    (out / "hard_cn_queries.json").write_text(json.dumps(hard_cn))
    (out / "hard_path_queries.json").write_text(json.dumps(hard_path))
    meta = {
        "dataset": dataset["name"],
        "seed": seed,
        "n_test_pos": int(len(split.test_pos)),
        "dm_coverage": float(len(dm_pos) / max(1, len(split.test_pos))),
        "dm_matched": int(len(dm_pos)),
        "val_dm_coverage": float(len(val_dm_pos) / max(1, len(split.val_pos))),
        "train_dm_coverage": float(len(train_dm_pos) / max(1, len(split.train_pos))),
        "hard_cn": hard_cn_meta,
        "hard_path": hard_path_meta,
        "dc_meta": dc_meta,
        "val_dc_meta": val_dc_meta,
        "train_dc_meta": train_dc_meta,
        "n_val_union": int(len(val_union)),
        "n_test_union": int(len(test_union)),
        "n_context_a": int(len(context_a)),
        "n_hard_cn_unique_neg": int(len(_unique_pairs(hard_cn_neg, split.n_nodes))),
        "n_hard_path_unique_neg": int(len(_unique_pairs(hard_path_neg, split.n_nodes))),
    }
    (out / "candidate_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"split": split, "features": features, "meta": meta, "dir": out}


def _unique_pairs(pairs: np.ndarray, n_nodes: int) -> np.ndarray:
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return unique_union_pairs([pairs], n_nodes)


def load_frozen(dataset: str, seed: int) -> dict:
    path = candidate_dir(dataset, seed)
    payload = np.load(path / "candidates.npz")
    meta = json.loads((path / "candidate_meta.json").read_text())
    hard_cn = json.loads((path / "hard_cn_queries.json").read_text())
    hard_path = json.loads((path / "hard_path_queries.json").read_text())
    dm_records = pd.read_csv(path / "dm_match_records.csv")
    return {
        "payload": payload,
        "meta": meta,
        "hard_cn": hard_cn,
        "hard_path": hard_path,
        "dm_records": dm_records,
        "dir": path,
    }


def freeze_all(datasets=("Facebook", "LastFM"), seeds=ALL_SEEDS) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        for seed in seeds:
            print(f"[freeze] {dataset} seed={seed}", flush=True)
            result = freeze_candidates(dataset, seed)
            rows.append(result["meta"])
            print(
                f"  DM coverage={result['meta']['dm_coverage']:.3f} "
                f"Hard-CN any={result['meta']['hard_cn']['coverage_any']:.3f} "
                f"Hard-Path any={result['meta']['hard_path']['coverage_any']:.3f}",
                flush=True,
            )
    frame = pd.json_normalize(rows)
    out = PHASE3_ROOT / "negative_sampling"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "candidate_freeze_summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates(["dataset", "seed"], keep="last")
    frame.to_csv(summary_path, index=False)
    return frame
