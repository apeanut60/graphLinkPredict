# 问题分级与处理

本轮没有发现需要重训或改评价协议的 BLOCKER / MAJOR 有效性错误。

## 分级计数

- BLOCKER: 0
- MAJOR: 0
- MINOR: 3
- LIMITATION: 11

## 已补做、且不改历史目录的事项

1. Hard-negative 匹配正边子集对照已从冻结 Context B 预测重算，写入 `negative_sampling/`。OCN 分数直接提取，没有因子集重选而重新归一化。
2. Facebook Hard-CN 残余 CN 差仍在：五种子正例平均 CN 19.77，负例 10.86。正式名称改为 `CN-aware hard negative sampling`。
3. OCN 验证上下文与测试 Context B 组成不同，已用冻结候选核验。测试正边未进入验证并集。

## 未做的修复

- 未重训。
- 未重生候选。
- 未改评价协议。
- 未改历史 Findings / 表格 / checkpoint。
- 官方实现仍无法运行。
- 融合、训练负采样控制、缺边实验仍缺逐候选预测，保持部分可验证。

## 最小非训练修复

没有对历史实验文件做修复。验收新增文件只写在 `analysis/final_audit/`。
