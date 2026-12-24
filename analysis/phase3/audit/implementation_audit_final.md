# 第三轮实现审计

本文件记录第三轮对既有适配实现的核对结果。当前环境仍然不能直接运行官方 OCN / Refined-GAE 脚本，因为缺少 CUDA、DGL、PyG 和 `torch_sparse`。因此正式名称继续使用 `OCN` 适配实现和 `Refined-GAE-adapted`。

## 1. Refined-GAE-adapted

对照论文 arXiv:2411.03845、官方仓库 GraphPKU/Refined-GAE commit `5bcf00ee42134a31995bbc7bcc5359810aa99b6c`，以及本项目 `analysis/lp_v2/refined_gae.py`：

| 项目 | 本项目实现 | 审计结论 |
|---|---|---|
| 节点输入 | 无可训练以外的节点属性；`nn.Embedding` | 符合 featureless 设定 |
| 可学习节点 embedding | 正交初始化的 `nn.Embedding` | 已实现 |
| GNN 传播 | 两步线性 GraphConv + residual | 适配实现，不是 DGL GraphConv |
| 邻接归一化 | 加自环后 `D^{-1/2} A D^{-1/2}` | 已实现 |
| self-loop | `adj_tensor` 显式加单位阵 | 已实现 |
| 预测器 | Hadamard MLP，不是纯内积 | 已实现；因此不能把最终分数直接等同于 `z_u^T z_v` |
| 目标边 masking | 监督/验证/测试正边本来就不在 Structure Graph 中 | 与本项目划分一致；不是官方 OGB `maskinput` 的逐 batch 遮蔽 |
| 训练正负样本 | 原协议使用 Standard 训练负例 | 第三轮另做 Standard/DC/DM 训练负例控制 |
| dropout / eval | 训练 `model.train()`，验证和推理 `model.eval()` | 已核对 |
| loss | BCEWithLogits | 已核对 |
| 分数方向 | logit 越大越像正边 | 已核对 |
| checkpoint 选择 | 验证集 ROC-AUC 早停 | 已核对 |
| embedding 提取 | `encode_numpy()` 返回传播后的节点表示 | 第三轮新增，不使用最终预测分数冒充 embedding |

结论：当前结果必须继续称为 `Refined-GAE-adapted`，不能写成官方实现的完整复现。

## 2. OCN

对照论文 arXiv:2505.19719、官方仓库 qingpingmo/OCN commit `530c142779f3039fd978e97a2e775426d9d3d49f`：

- 主模型仍是官方 `cn5` / `CNLinkPredictorOringin` 的适配，不是 OCNP / `cn7`。
- 论文第 7.2 节消融：OCN-Orth 去掉 normalizedCN 权重并保留正交化；OCN-normalizedCN 保留 normalizedCN 并去掉正交化。
- 第三轮新增的 `OCN-Base` 同时关闭正交化和 normalizedCN，使用原始 CN1/CN2 权重。这是本项目额外构造的控制变体，不是原论文已有模型。
- 关闭 normalizedCN 并不等于删除全部归一化：OCN-Orth 仍保留正交化后的 CN2，只是不再做列和归一化。
- 列归一化仍然依赖当前候选集合。第三轮主测试上下文改为预先冻结的 Context B。
- 验证阶段改为冻结的 Validation Standard/DC/DM 并集，不再使用 `batch=1024` 选 checkpoint。

## 3. 历史结果保留

第一轮 `analysis/phase1_v2/`、第二轮 `analysis/phase2/`、历史 notebook `results/facebook/` 均未覆盖。第三轮新结果只写入 `analysis/phase3/`。
