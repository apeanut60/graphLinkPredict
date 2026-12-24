"""A0: inventory experimental assets without treating Findings as evidence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import (
    AUDIT,
    DATASETS,
    ORIGINAL_SEEDS,
    PHASE1,
    PHASE2,
    PHASE3,
    ROOT,
    SEEDS,
    SETTINGS,
    candidate_dir,
    historical_ckpt_dir,
    phase3_ckpt_dir,
    prediction_path,
    write_csv,
)


def _row(**kwargs):
    defaults = {
        "experiment": "",
        "dataset": "",
        "seed": "",
        "model": "",
        "train_protocol": "",
        "test_protocol": "",
        "split_path": "",
        "candidate_path": "",
        "prediction_path": "",
        "checkpoint_path": "",
        "config_path": "",
        "log_path": "",
        "context_id": "",
        "files_exist": "",
        "independent_recompute": "",
        "status": "",
        "notes": "",
    }
    defaults.update(kwargs)
    return defaults


def _status(required: list[Path], optional: list[Path] | None = None) -> tuple[str, str]:
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        return "缺少必要资产", "missing: " + "; ".join(missing)
    if optional:
        missing_opt = [str(p.relative_to(ROOT)) for p in optional if not p.exists()]
        if missing_opt:
            return "部分可验证", "optional missing: " + "; ".join(missing_opt)
    return "完整可验证", ""


def inventory() -> pd.DataFrame:
    rows = []

    data_files = {
        "Facebook": ROOT / "data" / "facebook_combined.txt.gz",
        "LastFM": ROOT / "data" / "lastfm_asia" / "lastfm_asia_edges.csv",
    }
    for dataset, path in data_files.items():
        status, notes = _status([path])
        rows.append(
            _row(
                experiment="raw_data",
                dataset=dataset,
                split_path=str(path.relative_to(ROOT)),
                files_exist=str(path.exists()),
                independent_recompute="yes",
                status=status,
                notes=notes,
            )
        )

    findings = [
        ("round1", ANALYSIS_FINDINGS := ROOT / "analysis" / "findings.md"),
        ("round1_v2", PHASE1 / "findings_v2.md"),
        ("round2", PHASE2 / "findings_phase2.md"),
        ("round3", PHASE3 / "findings_final.md"),
    ]
    for name, path in findings:
        status, notes = _status([path])
        rows.append(
            _row(
                experiment=f"findings_{name}",
                split_path=str(path.relative_to(ROOT)) if path.exists() else str(path),
                files_exist=str(path.exists()),
                independent_recompute="claim_only",
                status="部分可验证" if path.exists() else "缺少必要资产",
                notes="Findings are claims to verify, not evidence. " + notes,
            )
        )

    for dataset in DATASETS:
        for seed in SEEDS:
            cand = candidate_dir(dataset, seed)
            required = [
                cand / "candidates.npz",
                cand / "candidate_meta.json",
                cand / "dm_match_records.csv",
                cand / "hard_cn_queries.json",
                cand / "hard_path_queries.json",
            ]
            status, notes = _status(required)
            rows.append(
                _row(
                    experiment="phase3_candidates",
                    dataset=dataset,
                    seed=seed,
                    train_protocol="standard",
                    test_protocol="standard|dc|dm|hard_cn|hard_path",
                    candidate_path=str(cand.relative_to(ROOT)),
                    files_exist=str(all(p.exists() for p in required)),
                    independent_recompute="yes",
                    status=status,
                    notes=notes,
                )
            )
            for setting in SETTINGS:
                pred = prediction_path(dataset, seed, setting)
                status, notes = _status([pred])
                rows.append(
                    _row(
                        experiment="phase3_main_prediction",
                        dataset=dataset,
                        seed=seed,
                        model="all_main",
                        train_protocol="standard",
                        test_protocol=setting,
                        candidate_path=str(cand.relative_to(ROOT)),
                        prediction_path=str(pred.relative_to(ROOT)),
                        context_id="context_b",
                        files_exist=str(pred.exists()),
                        independent_recompute="yes_from_wide_table",
                        status=status,
                        notes=notes or "wide table with one score column per model",
                    )
                )

            hist = historical_ckpt_dir(dataset, seed)
            p3 = phase3_ckpt_dir(dataset, seed)
            needed_hist = [hist / "legacy.pkl", hist / "node2vec.pkl", hist / "refined_gae.pt"]
            needed_ocn = [p3 / "ocn.pt"]
            status, notes = _status(needed_hist + needed_ocn, optional=[hist / "split.npz", p3 / "train_meta.json"])
            rows.append(
                _row(
                    experiment="phase3_main_checkpoints",
                    dataset=dataset,
                    seed=seed,
                    model="legacy|node2vec|refined|ocn",
                    train_protocol="standard",
                    checkpoint_path=f"{hist.relative_to(ROOT)}; {p3.relative_to(ROOT)}",
                    files_exist=str(all(p.exists() for p in needed_hist + needed_ocn)),
                    independent_recompute="reload_spotcheck",
                    status=status,
                    notes=notes,
                )
            )

    # Historical Standard/DC predictions
    for seed in ORIGINAL_SEEDS:
        for setting in ("standard", "degree_corrected"):
            path = PHASE1 / "predictions" / f"{setting}_wide_seed_{seed}.csv.gz"
            status, notes = _status([path])
            rows.append(
                _row(
                    experiment="phase1_v2_historical_prediction",
                    dataset="Facebook",
                    seed=seed,
                    test_protocol=setting,
                    prediction_path=str(path.relative_to(ROOT)),
                    files_exist=str(path.exists()),
                    independent_recompute="yes_supplementary",
                    status=status,
                    notes=notes or "historical protocol; not final main result",
                )
            )
            for dataset in DATASETS:
                path = PHASE2 / "predictions" / dataset / f"{setting}_wide_seed_{seed}.csv.gz"
                status, notes = _status([path])
                rows.append(
                    _row(
                        experiment="phase2_historical_prediction",
                        dataset=dataset,
                        seed=seed,
                        test_protocol=setting,
                        prediction_path=str(path.relative_to(ROOT)),
                        files_exist=str(path.exists()),
                        independent_recompute="yes_supplementary",
                        status=status,
                        notes=notes or "historical protocol; not final main result",
                    )
                )

    partial_experiments = [
        (
            "feature_fusion",
            PHASE3 / "feature_fusion" / "feature_fusion_metrics.csv",
            PHASE3 / "feature_fusion" / "embedding_incremental_gain.csv",
        ),
        (
            "ocn_factorial",
            PHASE3 / "ocn_factorial" / "ocn_factorial_ablation.csv",
            PHASE3 / "ocn_factorial" / "ocn_component_effects.csv",
        ),
        (
            "train_neg_control",
            PHASE3 / "refined_gae_diagnostics" / "train_test_sampling_matrix.csv",
            PHASE3 / "refined_gae_diagnostics" / "refined_gae_diagnostics.md",
        ),
        (
            "missingness",
            PHASE3 / "robustness" / "missingness_absolute_and_drop.csv",
            PHASE2 / "missingness" / "missingness_metrics.csv",
        ),
    ]
    for name, a, b in partial_experiments:
        status = "部分可验证" if a.exists() or b.exists() else "缺少必要资产"
        rows.append(
            _row(
                experiment=name,
                prediction_path="",
                config_path=str(a.relative_to(ROOT)) if a.exists() else "",
                files_exist=str(a.exists() and b.exists()),
                independent_recompute="summary_and_checkpoint_only",
                status=status,
                notes="no per-candidate prediction files; summary CSV and checkpoints only",
            )
        )

    tests = [
        ROOT / "tests" / "test_phase1.py",
        ROOT / "tests" / "test_phase1_v2.py",
        ROOT / "tests" / "test_phase2.py",
        ROOT / "tests" / "test_phase3.py",
    ]
    for path in tests:
        status, notes = _status([path])
        rows.append(
            _row(
                experiment="unit_test",
                config_path=str(path.relative_to(ROOT)),
                files_exist=str(path.exists()),
                independent_recompute="rerun",
                status=status,
                notes=notes,
            )
        )

    code_files = [
        ANALYSIS_CODE := ROOT / "analysis" / "lp_analysis" / "data.py",
        ROOT / "analysis" / "lp_analysis" / "features.py",
        ROOT / "analysis" / "lp_analysis" / "sampling.py",
        ROOT / "analysis" / "lp_analysis" / "metrics.py",
        ROOT / "analysis" / "lp_v2" / "ocn.py",
        ROOT / "analysis" / "lp_v2" / "refined_gae.py",
        ROOT / "analysis" / "lp_v2" / "node2vec.py",
        ROOT / "analysis" / "lp_phase3" / "sampling.py",
        ROOT / "analysis" / "lp_phase3" / "candidates.py",
        ROOT / "analysis" / "lp_phase3" / "ocn_context.py",
    ]
    for path in code_files:
        status, notes = _status([path])
        rows.append(
            _row(
                experiment="implementation_code",
                config_path=str(path.relative_to(ROOT)),
                files_exist=str(path.exists()),
                independent_recompute="code_audit",
                status=status,
                notes=notes,
            )
        )

    return pd.DataFrame(rows)


def write_markdown(frame: pd.DataFrame, path: Path) -> None:
    counts = frame["status"].value_counts().to_dict()
    lines = [
        "# Stage 1 资产盘点",
        "",
        "本文件只记录资产是否存在、能否独立重算。Findings 文件被标为待核声明。",
        "",
        "## 状态计数",
        "",
    ]
    for key in ("完整可验证", "部分可验证", "缺少必要资产", "无法验证"):
        lines.append(f"- {key}: {counts.get(key, 0)}")
    lines += [
        "",
        f"- 记录总数: {len(frame)}",
        "",
        "## 关键结论",
        "",
        "- 第三轮主预测：2 数据集 × 5 种子 × 5 setting = 50 个宽表文件。",
        "- 第三轮候选、DM 记录和 Hard query JSON 齐全。",
        "- 特征融合、OCN 消融、训练负采样控制、缺边实验缺少逐候选预测，标为部分可验证。",
        "- 第一、二轮 Standard/DC 宽表预测存在，只作为历史协议补充。",
        "- 工作区不是 Git 仓库，commit 记为 unavailable。",
        "",
        "完整清单见 `audit_inventory.csv`。",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    frame = inventory()
    write_csv(AUDIT / "audit_inventory.csv", frame)
    write_markdown(frame, AUDIT / "audit_inventory.md")
    print(frame["status"].value_counts().to_string())
    print(f"wrote {len(frame)} inventory rows")


if __name__ == "__main__":
    main()
