# 第三轮实验索引

历史结果保留在 `results/facebook/`、`analysis/phase1_v2/` 和 `analysis/phase2/`。第三轮只写入 `analysis/phase3/`。

## 协议与审计

- `audit/evaluation_protocol_final.md`
- `audit/implementation_audit_final.md`
- `run_manifest.json`
- `findings_final.md`

## P0 度匹配负采样

- `negative_sampling/degree_matching_quality.csv`
- `negative_sampling/degree_matching_joint_distribution.csv`
- `negative_sampling/degree_matching_diagnostics.md`
- `negative_sampling/negative_sampling_comparison.csv`
- `negative_sampling/negative_sampling_comparison.png`
- `negative_sampling/candidates/`

## P1 OCN 上下文

- `ocn_context/ocn_context_sensitivity.csv`
- `ocn_context/ocn_context_auc.csv`
- `ocn_context/ocn_final_selection.csv`
- `ocn_context/ocn_context_findings.md`

## P2 Refined-GAE 诊断

- `refined_gae_diagnostics/refined_gae_diagnostics.md`
- `refined_gae_diagnostics/score_degree_correlations.csv`
- `refined_gae_diagnostics/embedding_norm_statistics.csv`
- `refined_gae_diagnostics/score_distributions.csv`
- `refined_gae_diagnostics/train_test_sampling_matrix.csv`

## P3 困难负样本

- `hard_negatives/hard_negative_sampling_quality.csv`
- `hard_negatives/hard_negative_global_metrics.csv`
- `hard_negatives/hard_negative_local_ranking_metrics.csv`
- `hard_negatives/query_level/`
- `hard_negatives/hard_negative_findings.md`

## P4 OCN 因子消融

- `ocn_factorial/ocn_factorial_ablation.csv`
- `ocn_factorial/ocn_component_effects.csv`
- `ocn_factorial/ocn_component_interactions.csv`
- `ocn_factorial/ocn_factorial_findings.md`

## P5 特征融合

- `feature_fusion/feature_fusion_metrics.csv`
- `feature_fusion/embedding_incremental_gain.csv`
- `feature_fusion/feature_fusion_cn_groups.csv`
- `feature_fusion/feature_fusion_findings.md`

## P6 AUC 分解

- `auc_decomposition/auc_decomposition_cells.csv`
- `auc_decomposition/auc_decomposition_summary.csv`
- `auc_decomposition/auc_decomposition_findings.md`

## P7 种子扩展

- `seed_extension/extra_seed_metrics.csv`
- `seed_extension/five_seed_metrics.csv`
- `seed_extension/paired_seed_differences.csv`
- `seed_extension/seed_extension_summary.csv`

## P8 稳健性

- `robustness/topk_structure_profiles.csv`
- `robustness/topk_overlap.csv`
- `robustness/cn_community_results.csv`
- `robustness/missingness_absolute_and_drop.csv`
- `robustness/missingness_ocn_context_b_rescore.csv`
- `robustness/robustness_findings.md`

## P9 最终表与预测

- `tables/final_main_results.csv`
- `tables/final_cn_group_results.csv`
- `tables/final_ocn_ablation_results.csv`
- `tables/final_hard_negative_results.csv`
- `tables/final_robustness_results.csv`
- `tables/final_feature_fusion_results.csv`
- `tables/final_compute_cost.csv`
- `predictions/`
- `checkpoints/`
- `figures/`

## 测试

- `tests/test_phase3.py`
- `tests/test_phase1.py`
- `tests/test_phase1_v2.py`
- `tests/test_phase2.py`
