# 第二轮实现审计

本审计覆盖 node2vec、Refined-GAE-adapted 和 OCN。数值证据在 `implementation_audit_evidence.json`。单元测试在 `tests/test_phase2.py` 与 `tests/test_phase1_v2.py`。

## 1. 来源与命名

| 方法 | 论文 | 官方代码 | 本项目名称 | 说明 |
|---|---|---|---|---|
| node2vec | Grover & Leskovec, arXiv:1607.00653 | 原计划 PyG Node2Vec；当前环境缺 `torch_cluster` / `pyg_lib` | node2vec | 自行实现二阶偏置游走 + gensim skip-gram + 逻辑回归 |
| Refined-GAE | Li et al., arXiv:2411.03845 | GraphPKU/Refined-GAE `5bcf00ee42134a31995bbc7bcc5359810aa99b6c`，`train_wo_feat.py` | Refined-GAE-adapted | PyTorch 适配，不是 OGB 复现 |
| OCN | Mo et al., arXiv:2505.19719 | qingpingmo/OCN `530c142779f3039fd978e97a2e775426d9d3d49f`，`predictor cn5` | OCN | 官方 `CNLinkPredictorOringin` 适配，不是 OCNP / `cn7` |

当前环境不能直接运行官方 Refined-GAE 或 OCN 脚本，因为缺少 DGL、CUDA、PyG 和 `torch_sparse`。因此没有官方二进制输出可逐位对照；对照的是官方源码路径、公式和本项目 checkpoint 重载。

## 2. node2vec

论文二阶转移：回到前一节点权重 `1/p`，前一节点的邻居权重 `1`，否则 `1/q`。

手算例子：边为 `(0,1),(1,2),(1,3),(0,3)`，当前点 1、前一点 0、`p=1`、`q=0.5`。邻居顺序为 `[0,2,3]`，未归一化权重应为 `[1, 2, 1]`，归一化后为 `[0.25, 0.50, 0.25]`。审计脚本得到的权重与此一致，和为 1。

游走只在给定边上移动。示例游走 `[2,1,0,1,3,1]` 的每一步都是图中的边。

Facebook seed 42 重新加载 `node2vec.pkl` 后，与第一轮 Standard 预测的最大绝对差为 **0**。17648 个候选对按行对齐，且全部满足 `source < target`。

负例采样检查：LastFM 三个划分种子上，训练/验证/测试负边都不在完整已知边集中；Degree-corrected 负边同样不与已知边重叠。

## 3. Refined-GAE-adapted

与原论文 / 官方代码的主要差异保持第一轮记录：

- 官方用 DGL GraphConv，本项目用 PyTorch 稀疏乘；
- 消息传递图是 60% Structure Graph，不是 OGB train graph；
- 指标是 ROC-AUC / AP，不是 Hits@K；
- 隐藏维度和 epoch 按本项目验证集搜索，不照搬 DDI 设置；
- 官方 `maskinput` 用于去掉当前训练正边；本协议中监督训练正边本来就不在 Structure Graph 中。

小图上编码器输出形状为 `(30, 16)`。玩具模型参数量 1857。checkpoint 重载后预测最大绝对差为 **0**。

Facebook seed 42 重新加载 `refined_gae.pt` 后，与第一轮 Standard 预测的最大绝对差为 **0**。

训练图检查：玩具划分中，Structure Graph 与 train / val / test 正边的交集都是 0。

## 4. OCN

论文与官方代码对应关系见 `analysis/model_integration/ocn_mapping.md` 和本轮 `ocn_inference_audit.md`。

关键计算：

- `cn1 = overlap(A[u], A[v])`
- `cn2 = overlap(A[u], A^2[v])`，保留官方入口定义，不展开论文 `CN^2` 的全部 `(k1,k2)` 组合
- `cn1` 列归一化复现官方空列置 1、列和为 1 再置 0 的细节
- 正交化使用训练期运行内积；`eval()` 不更新 `innerprod`
- 预测头为 `xcn1` / `xcn2` 聚合、Hadamard MLP 和线性打分

玩具图上，batch=8 与完整集合评分的最大绝对差为 0.0209，说明即使小图也会出现 batch 依赖。checkpoint 重载后 batch=8 预测最大绝对差为 **0**。

Facebook seed 42 按第一轮 `batch_size=1024` 重载打分，与第一轮保存的 OCN 分数最大绝对差为 **0**。这说明第一轮数字可复现，但复现的是固定 batch 上下文。

玩具图上把 5 行 CN 扩成 15 行后，前 5 行归一化结果的最大差为 0。这不否定 batch 依赖：如果新增候选没有改变前 5 行涉及的列和，归一化可以不变。Facebook 上的 Test B–E 已经给出列和变化导致分数变化的直接证据。

OCN 训练和推理都只把 Structure Graph 当作邻接。测试标签不进入编码器。第二轮测试评分改用无标签并集上下文，见 `evaluation_protocol_v3.md`。

## 5. 参数量

参数量随节点数和隐藏维度变化。Facebook 第一轮记录：

- node2vec：`4039 × 128` 嵌入，另加逻辑回归头
- Refined-GAE-adapted：seed 42 为 599681；seed 66/328 为 1363201
- OCN：seed 66 为 292485；seed 42/328 为 650501

LastFM 参数量在各 seed 的 `train_meta.json` 中按实际选中配置记录。

## 6. 分数对齐与可复现性

- 候选对统一为 `(min(u,v), max(u,v))`
- Top-K 同分时按 source、target 升序打破平局
- 第一轮 Facebook 三个学习模型 checkpoint 重载后，Standard 分数与保存预测一致
- 第二轮没有覆盖 `analysis/phase1_v2/` 或 `results/facebook/`

## 7. 未发现需要推翻实现的编码错误

本轮没有发现 node2vec 转移写反、Refined-GAE 把测试边加入消息传递、或 OCN 分数与候选错位。发现的实质问题是 OCN 官方 batch 列归一化导致评价上下文依赖。该问题通过固定评价协议处理，而不是改写官方归一化后仍称为原始 OCN。
