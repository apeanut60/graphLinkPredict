# OCN 推理审计

本文件只记录第二轮在冻结的第一轮 Facebook checkpoint 上实际跑出的推理实验。第一轮预测与 `analysis/phase1_v2/` 未被覆盖。

## 1. 审计对象

| 项目 | 取值 |
|---|---|
| 模型 | 第一轮适配实现的 OCN / 官方 `cn5` / `CNLinkPredictorOringin` |
| 官方仓库 | https://github.com/qingpingmo/OCN |
| 对照 commit | `530c142779f3039fd978e97a2e775426d9d3d49f` |
| Checkpoint | `analysis/phase1_v2/checkpoints/seed_{42,66,328}/ocn.pt` |
| 数据 | Facebook，SHA256 `125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7` |
| 模式 | `eval()`；节点表示只由 Structure Graph 编码 |
| 第一轮推理 | `batch_size=1024`，候选顺序为正边后接负边 |

官方 `NeighborOverlap_large.py` 的 `test()` 同样先 `model.eval()` / `predictor.eval()`，再按 `PermIterator(..., batch_size, False)` 分批计算 `adjoverlap` 并调用 predictor。官方默认 `batch_size=8192`。本项目第一轮使用 1024，是适配实现的评价 batch，不是官方默认值。

## 2. 官方代码路径中与 batch 有关的计算

在 commit `530c1427` 的 `model.CNLinkPredictorOringin.multidomainforward` 中：

1. `cn1` / `cn2` 只针对**当前 batch 的候选边**构造，矩阵行数等于当前 batch 大小，列数等于节点数。
2. `col_sum = cn1.sum(dim=0)` 是当前 batch 的列和，不是全图或全测试集统计量。
3. 空列被改成 1 后做倒数；对 `cn1`，列和等于 1 的列再被置 0。这是官方实现细节，本项目按同样规则复现。
4. 正交化使用的 `innerprod` 只在 `training=True` 时更新；`eval()` 复用训练结束时冻结的运行内积。
5. 正交化之后的 `cn2` 再次按**当前 batch**列和归一化。
6. 随后 `normalized_cn @ x` 把共同邻居列上的节点表示聚合到候选边上。

因此，同一节点对的 CN 取值由 Structure Graph 决定，但该节点作为共同邻居时的列归一化系数取决于同一 batch 里还有哪些候选边。这是官方算法在 mini-batch 实现中的固有性质，不能预先判定为编码错误。

本项目没有删除归一化，也没有改成任意全局归一化后继续称为原始 OCN。

## 3. 测试设计

对每个 Facebook split seed，固定 checkpoint、Structure Graph、节点表示、`eval()` 和随机状态。比较：

- Test A：第一轮 batch=1024、正边后接负边；并重复一次测量浮点误差。
- Test B：只打乱候选顺序，再按原位置恢复。
- Test C：batch size = 256 / 1024 / 4096，以及完整候选集一次评分。
- Test D：固定 2000 条混合正负目标候选，先插入 4000 条额外非边，使目标候选与新候选共享 batch。
- Test E：同一条目标正边分别放入 Standard 候选 batch 和额外非边 batch。

完整数值见 `ocn_batch_sensitivity.csv`、`ocn_same_pair_batches.csv` 和图 `../figures/ocn_batch_sensitivity.png`。

## 4. 四类变化必须分开

### 4.1 纯浮点 / 重复推理

三个种子上 Test A 重复推理的最大绝对分数差都是 **0**。没有 NaN 或 Inf。因此后续差异不是普通浮点抖动。

### 4.2 候选排列改变

Test B 只改变顺序，batch size 仍为 1024。相对第一轮原始分数：

| seed | max \|Δscore\| | mean \|Δscore\| | Spearman | Kendall | Top-100 重合 | Standard AUC |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 10.99 | 0.177 | 0.982 | 0.933 | 0.78 | 0.9863 |
| 66 | 15.51 | 0.349 | 0.956 | 0.860 | 0.36 | 0.9844 |
| 328 | 15.33 | 0.253 | 0.969 | 0.892 | 0.31 | 0.9850 |

第一轮原始 Standard AUC 约为 0.995。只打乱顺序就会让 AUC 下降约 0.009–0.011，Top-100 重合可降到 0.31。

### 4.3 batch size 改变

相对原始 batch=1024：

| 方案 | seed 42 AUC | seed 66 AUC | seed 328 AUC | 最小 Top-100 重合 |
|---|---:|---:|---:|---:|
| batch 256 | 0.9956 | 0.9927 | 0.9941 | 0.16 |
| batch 4096 | 0.9907 | 0.9914 | 0.9917 | 0.01 |
| 完整 17648 候选一次评分 | 0.9889 | 0.9889 | 0.9889 | 0.00 |

完整集合评分把 Standard AUC 稳定拉到约 0.9889。seed 328 上，完整集合与原始 Top-100 重合为 0。AUC 仍高，但高排名集合对 batch 极敏感。

Degree-corrected 上，原始 batch=1024 的三种子平均 AUC 为 0.9913；完整集合评分后为 0.9792。

### 4.4 候选集合组成改变

修正后的 Test D 把额外非边放在目标候选之前，因此目标候选会进入不同组成的 batch。目标候选分数相对“只评这 2000 条”发生变化：

| seed | max \|Δscore\| | mean \|Δscore\| | Spearman | Top-100 重合 | 目标子集 AUC（扩充后） |
|---|---:|---:|---:|---:|---:|
| 42 | 11.03 | 0.078 | 0.991 | 0.91 | 0.9953 |
| 66 | 14.56 | 0.110 | 0.984 | 0.85 | 0.9919 |
| 328 | 8.85 | 0.061 | 0.990 | 0.87 | 0.9934 |

Test E 中，同一条正边在两个组成不同的 1024 batch 里，分数差分别为 7.84、1.14、12.88。这直接证明单条边的分数依赖同 batch 的其他候选。

第一轮已经记录：同一正边在 Standard 与 Degree-corrected 的原始 batch 推理中分数可以不同。本轮复测，原始 batch 下正边最大绝对差达到 7.38（seed 66）。

## 5. 是否使用了测试标签

列归一化只使用当前候选边在 Structure Graph 上算出的 CN 矩阵列和。它使用未标注候选对的身份，不使用这些候选的正负标签，也不把测试正边写回训练图。

官方测试流程分别对 `pos_test_edge` 和 `neg_test_edge` 分批打分。这意味着官方 Hits@K 评价同样让正负候选处于不同 batch 上下文。本项目第一轮把正负候选按“正边后接负边”拼成一个列表再按 1024 分批，因此第一轮 batch 组成与官方正负分开推理也不完全相同。

## 6. 对第一轮结论的影响

第一轮 Facebook Standard 上 OCN 排名第一，AUC 0.9950，这一数字对应的是 **batch=1024 且正边后接负边** 的固定上下文，不是对候选分批不敏感的分数。

在完整候选集一次评分或 Standard∪Degree-corrected 并集上下文下，Facebook Standard 上 OCN 平均 AUC 降到约 0.9886–0.9889。此时它不再高于 Struct-LR（0.9919）和 GAE+Struct（0.9909）。Degree-corrected 上 OCN 仍为三种子平均第一，但优势从约 0.013 缩小到约 0.001。

因此：

- 第一轮 OCN 分数可以复现，但必须标注为依赖固定评价上下文。
- 不能把第一轮 Standard 排名直接当成与 batch 无关的最终结论。
- 第二轮主比较改用固定无标签并集上下文，详见 `evaluation_protocol_v3.md`。
- 第一轮原始数字保留在 `analysis/phase1_v2/`，修订对照写在 `analysis/phase2/`。

## 7. 本轮没有做的修改

- 没有删除 OCN 归一化。
- 没有把 batch 列归一化改成全图度归一化后仍称为原始 OCN。
- 没有为了提高 OCN 成绩改负采样。
- 没有把测试标签送进节点编码或训练图。
