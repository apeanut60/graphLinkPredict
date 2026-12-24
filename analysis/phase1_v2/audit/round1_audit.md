# 第一轮修补前审计

审计对象是当前仓库，而不是任务说明中的假定结构。

## 仓库现状

- 原始实现仍是 `link_prediction.ipynb`。
- 第一阶段分析代码在 `analysis/lp_analysis/`，结果在 `analysis/` 与 `results/facebook/`。
- 没有 node2vec、Refined-GAE、OCN。
- 当前 GAE 是两层 ID-embedding GAE + 内积 / LR 头。
- L3-norm 是路径归一化对照，不是 OCN。
- 第一阶段 Standard 使用历史 notebook 分数，Degree-corrected 使用重拟合模型，配对不严格。

## 数据协议核对

- 数据文件：`data/facebook_combined.txt.gz`
- 节点 4039，无向边 88234
- 划分种子 42 / 66 / 328
- 每个种子 Structure Graph 52940 条边，测试正边 8824 条
- 该协议本轮保持不变

## 环境

- 可用环境：`linkPred`
- 无 CUDA；MPS 可用，但本轮训练默认 CPU 以减少非确定性
- 无 PyG 运行时依赖、无 DGL、无 gensim（审计后为 node2vec 安装 gensim）

## 本轮修复范围

1. 同一 checkpoint 配对评价
2. 补齐 node2vec、Refined-GAE-adapted、OCN-adapted
3. 统一重跑 Exp 1 / Exp 2
4. 不覆盖历史结果
5. 不做第二轮消融、非均匀缺边或 LFR
