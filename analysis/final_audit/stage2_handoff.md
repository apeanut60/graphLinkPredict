# Stage 2 交接

Stage 1 状态：**CONDITIONAL PASS**。不要在未阅读本文件前把 `findings_final.md` 直接写成课程报告。

## 可以进入报告主文的证据

- 五种子最终协议主表：`final_results/Main/recomputed_main_summary.csv`
- DM / PA 诊断：`negative_sampling/dm_audit.csv`，`pa_dm_auc.csv`
- Hard-negative 全候选与匹配正边子集：`negative_sampling/matched_positive_subset_summary.csv`
- AUC 分解：`math_stats/auc_decomposition_summary.csv`
- CN 组：`math_stats/cn_group_metrics.csv`
- OCN 上下文：`ocn_audit/context_a_vs_b_recompute.csv`
- 方法映射：`methodology_mapping/`

## 只能作为补充或条件结果

- 三种子 OCN 消融、特征融合、训练负采样控制
- 缺边实验，且必须保持 phase-2 v3 / Context B 重评分的协议边界
- 第一、二轮 Standard/DC 历史预测

## 报告中必须保留的限制

- 只有两个静态社交网络，随机删边不是未来边预测
- DC 不是严格度匹配
- Facebook Hard-CN 覆盖不足，且是 CN-aware 而非完美 CN 匹配
- OCN 依赖候选上下文；验证上下文与 Context B 不同
- Refined-GAE-adapted 与 OCN 都是适配实现
- 五次划分不是五个独立网络
- 社区标签是 Louvain 检测结果
- 工作区无 Git commit，追溯依赖 SHA256

## Stage 2 不要做的事

- 不要重训来改主结论
- 不要把三种子结果写进五种子主表
- 不要把 Context A / 协议 v3 的 OCN 分数写成最终主结果
- 不要把 Hard-CN 写成官方 HeaRT
- 本交接不授权开始写正式课程报告；是否进入 Stage 2 由后续任务决定
