# 实现说明

## 环境

- 实验环境：conda `linkPred`，Python 3.11，PyTorch 2.15.0，CPU。
- 本轮额外安装 `gensim==4.4.0`，仅用于 node2vec skip-gram。
- 未改动系统 Python，也未安装官方 Refined-GAE 所需的 DGL/CUDA，或官方 OCN 所需的 PyG / torch-sparse / pygho。

## node2vec

- 论文：Grover & Leskovec, arXiv:1607.00653。
- 当前环境的 PyG `Node2Vec` 能 import，但缺少 `torch_cluster` / `pyg_lib`，有偏随机游走无法运行。
- 本项目自行实现二阶偏置游走，并用单元测试核对 `1/p`、`1`、`1/q` 转移权重。
- 嵌入：gensim Word2Vec skip-gram，`workers=1`。
- 分类头：Hadamard 特征 + StandardScaler + LogisticRegression，与 SVD-LR 相同。
- 游走只使用 Structure Graph。
- 超参数按各 split 的验证 AUC 选择，搜索记录保存在 `checkpoints/seed_*/node2vec_trials.csv`。

## Refined-GAE-adapted

- 论文：Li et al., arXiv:2411.03845。
- 官方仓库：GraphPKU/Refined-GAE，commit `5bcf00ee42134a31995bbc7bcc5359810aa99b6c`。
- 官方无特征入口：`train_wo_feat.py`；编码器 `model.GCN`；预测头 `Hadamard_MLPPredictor`。
- 官方依赖 DGL 2.4 / CUDA，当前机器无法直接运行。
- 适配保留：可训练节点 embedding、线性传播、残差、Hadamard MLP、验证集选模。
- 与官方差异：
  - 用 PyTorch 稀疏乘实现 GraphConv，而不是 DGL。
  - 消息传递图是本项目 60% Structure Graph，不是 OGB train graph。
  - 评价指标是 ROC-AUC / AP，不是 Hits@K。
  - Facebook 规模小于 OGB，隐藏维度和 epoch 按验证集缩小搜索，不照搬 DDI 的 1024 维 / 500 epoch。
  - 官方 `maskinput` 用于从 train graph 去掉当前训练正边；本协议中这些边本来就不在 Structure Graph 中。
- 因此结果名称是 `Refined-GAE-adapted`，不能写成论文原始实验复现。
- 本项目原有 `GAE-dot` / `GAE-LR` 仍是两层普通 GAE，不是 Refined-GAE。

## OCN

- 见 `ocn_mapping.md`。
- 主模型对应官方 `cn5` / `CNLinkPredictorOringin`，不是 `cn7` OCNP。
- 实现类型：官方适配。
- 保留多阶 CN、列归一化、运行内积正交化、MPNN 聚合和 MLP 预测头。
- 稀疏后端改为 SciPy / PyTorch。
- 不把 L3-norm 或普通 GAE 称为 OCN。

## 旧模型

- SVD-LR、GAE-dot、GAE-LR、GAE+Struct、Struct-LR 按原 notebook 超参重训。
- 每个 seed 只训练一次，Standard 与 Degree-corrected 共用该 checkpoint。
- 历史 `results/facebook/` 与第一阶段 `analysis/` 输出保持不覆盖。
