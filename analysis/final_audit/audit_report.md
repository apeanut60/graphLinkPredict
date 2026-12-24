# Stage 1 最终实验验收报告

## 验收状态

**CONDITIONAL PASS**

主结果可以从原始预测独立重算，划分与候选完整，未发现需要重训的有效性错误。条件来自：官方实现未运行、部分辅助实验缺逐候选预测、Hard-CN 匹配不完美、工作区无 Git commit。

## 执行规模

- 盘点记录 112 条
- 重算完整图 2 个、Structure Graph 10 个、划分 10 个
- 审计候选 10 套；主预测 50 个宽表
- 补做 Hard-negative 匹配正边子集对照，不重训
- 独立重算 700 条主指标，并与第三轮表 700 条逐项对照
- OCN：上下文组成、跨 setting 分数、两遍分块、顺序/分块敏感性、原三种子 Context A/B、三种子 Standard 消融重评分
- 测试 4 个历史测试文件全部通过；checkpoint 抽查 2 数据集 × seed 42 × 5 个模型
- 未重训，未重生候选，未改评价协议，未覆盖历史目录

## 问题分级

- BLOCKER 0
- MAJOR 0
- MINOR 3
- LIMITATION 11

详见 `issue_register.csv`。

## 重要修正

没有改历史分数。验收新增了此前缺失的 Hard-negative 公平子集对照，并把 Facebook Hard-CN 的正式名称收紧为 `CN-aware hard negative sampling`。历史 OCN 映射草稿的作者笔误只在本目录纠正。

## 额外计算

- 补推理：OCN Context A/B 与 factorial Standard 重评分，用于核验，不替换主预测
- 子集指标重算：是
- 重训：否
- 重生候选：否
- 改协议：否

## 主结论

见 `findings_verified.md` 第 8 节。七项主结论中，六项 Supported，一项现象 Supported 而机制 Unresolved。

## 关键路径

- 盘点：`analysis/final_audit/audit_inventory.csv`
- 重算主表：`analysis/final_audit/numerical_verification/recomputed_main_summary.csv`
- 子集对照：`analysis/final_audit/negative_sampling/matched_positive_subset_summary.csv`
- 核验 Findings：`analysis/final_audit/findings_verified.md`
- 冻结清单：`analysis/final_audit/final_manifest.json`
- Stage 2 交接：`analysis/final_audit/stage2_handoff.md`
