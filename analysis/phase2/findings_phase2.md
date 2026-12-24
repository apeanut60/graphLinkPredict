# 社交网络链路预测比较研究：第二轮 Findings

本文只报告第二轮实际计算得到的结果。第一轮结果仍在 `analysis/phase1_v2/`，更早的 notebook 结果仍在 `results/facebook/`，均未被覆盖。第二轮主输出在 `analysis/phase2/`。

第二轮主评价中，OCN 使用协议 v3：把 Standard 与 Degree-corrected 的无标签候选去重后，在固定并集上一次评分，再按节点对提取各 setting。这不是第一轮 `batch=1024` 推理，也不是官方默认分批推理。详见 `audit/evaluation_protocol_v3.md`。

---

## 1. 本轮修复与实验完成情况

已完成：

1. **P0 推理审计。** 在冻结的 Facebook checkpoint 上完成 Test A–E。确认 OCN 分数依赖候选分批，并确定协议 v3。
2. **实现审计。** node2vec、Refined-GAE-adapted、OCN 的转移规则、checkpoint 重载、分数对齐和泄漏检查都有数值证据。
3. **LastFM Asia。** 从实际边文件核对为 7624 节点、27806 条无向边；完成三个种子、两种负采样和全部主方法训练评价。
4. **Top-K 与结构画像。** 先做对齐检查，再比较高排名边的结构特征。
5. **OCN 消融。** 按论文第 7.2 节重训 OCN-Orth 与 OCN-normalizedCN，并与 Full OCN 比较。
6. **非均匀缺边。** 固定监督/验证/测试，只减少 Structure Graph 可见边；Uniform 与 Node-centric 保留相同边数。
7. **自动测试。** `tests/test_phase1.py`、`tests/test_phase1_v2.py`、`tests/test_phase2.py` 共 33 项通过。

未完成或主动收缩的部分：

- 没有做 Facebook 最优超参数直接迁移到 LastFM 的额外实验。LastFM 主结果全部按本数据集验证集选参。
- 没有跑 OCN-3。本轮优先完成 Orth / normalizedCN / Full 对照。
- 当前环境仍不能直接运行官方 OCN / Refined-GAE 脚本，因为缺少 CUDA、DGL、PyG 和 `torch_sparse`。对照停留在官方源码路径和本项目适配实现。
- 缺边实验重训时，学习方法使用完整 Structure Graph 上已经选定的配置，再在可见子图上按验证集早停；没有重新做完整超参数搜索。这是预算约束，已记录。

---

## 2. OCN 推理可靠性

### 2.1 是否存在 batch 依赖

存在，而且不是浮点误差。

在 Facebook 三个种子、冻结 checkpoint、`eval()` 模式下：

- 重复第一轮推理的最大绝对分数差为 0。
- 只打乱候选顺序后，最大绝对分数差达到 10.99–15.51，Standard AUC 从约 0.995 降到 0.984–0.986，Top-100 重合可降到 0.31。
- batch size 改为 256、4096 或完整候选集，分数和排序都会变。完整集合评分下，Standard AUC 约为 0.9889。
- 同一条目标正边放入两个组成不同的 1024 batch，分数差为 1.14–12.88。

没有 NaN 或 Inf。

### 2.2 依赖来源

官方 `cn5` / `CNLinkPredictorOringin` 对**当前候选 batch**构造 CN 矩阵，并按该 batch 的列和做归一化。同一节点对的 CN 取值由 Structure Graph 决定，但列归一化系数取决于同 batch 的其他候选。`eval()` 不更新正交化运行内积，因此差异不是训练态统计量泄漏。

这是官方 mini-batch 实现的固有性质，本轮不把它预先判定为编码 bug。本轮也没有删除归一化，或改成任意全局归一化后继续称为原始 OCN。

官方测试还把正边和负边分开分批打分。第一轮把正边后接负边再按 1024 分批，因此第一轮上下文与官方默认流程也不完全相同。

### 2.3 对排序和 AUC 的实际影响

第一轮 Facebook Standard 上 OCN AUC 0.9950、排名第一，只在第一轮固定 batch 上下文中成立。

协议 v3 下，Facebook 三种子平均：

| 协议 | Standard AUC | Degree-corrected AUC |
|---|---:|---:|
| 第一轮 / official_batch，batch=1024 | 0.9950 ± 0.0002 | 0.9913 ± 0.0021 |
| 各 setting 完整集合一次评分 | 0.9889 ± 0.0000 | 0.9792 ± 0.0007 |
| 协议 v3 并集上下文 | 0.9886 ± 0.0002 | 0.9792 ± 0.0006 |

协议 v3 下，同一正边在 Standard 与 Degree-corrected 中的分数差为 0。第一轮原始 batch 下，该差值最大到 7.38。

### 2.4 最终评价协议

第二轮主比较采用协议 v3。它满足：可计算、不用测试标签、不把测试正边加入训练图、可复现、Standard 与 Degree-corrected 对同一节点对给出同一分数。它与官方分批推理不是同一评价。

### 2.5 是否需要修正第一轮结论

需要修正，但不是因为第一轮分数不能复现。按第一轮 batch=1024 重载 Facebook seed 42，OCN 分数与第一轮保存值的最大绝对差为 0。

需要修正的是解释范围：

- 第一轮“OCN 在 Facebook Standard 上排名第一”依赖固定评价上下文。
- 协议 v3 下，Facebook Standard 排名变为 Struct-LR、GAE+Struct、L3-norm、Katz、OCN。
- Facebook Degree-corrected 上 OCN 仍为第一，但与 GAE+Struct 的差距从约 0.013 缩小到约 0.001。

第一轮数字保留，修订对照写在 `tables/facebook_rescored_metrics.csv`。

---

## 3. 跨社交网络比较

### 3.1 结构差异

| 项目 | Facebook | LastFM Asia |
|---|---:|---:|
| 节点 / 无向边 | 4039 / 88234 | 7624 / 27806 |
| 平均度 | 43.69 | 7.29 |
| 平均聚类系数 | 0.606 | 0.219 |
| 传递性 | 0.519 | 0.179 |
| 密度 | 0.0108 | 0.00096 |
| 完整图孤立点 | 0 | 0 |
| 完整图连通分量 | 1 | 1 |
| Structure Graph 孤立点，seed 42 | 56 | 945 |
| Structure Graph 连通分量，seed 42 | 61 | 1049 |
| Standard 测试候选 CN=0 比例，seed 42 | 0.473 | 0.721 |
| 测试正边 CN=0 比例，seed 42 | 0.024 | 0.449 |

LastFM 边文件 SHA256 为 `548eacff61bff564ab5007831fa4a7a30e1a3956075ffd24e43310ed33555842`。原始文件无自环、无重复边、节点编号 0–7623 连续。用户属性和国家标签没有进入任何模型。预处理保留孤立点和全部连通分量。

LastFM 的 60% Structure Graph 明显碎裂。测试正边中约 307–329 条含有 Structure Graph 孤立端点。这些边没有被删除。Degree-corrected 采样按训练度加权，孤立点概率为 0，因此 DC 负样本不含孤立端点，而部分 DC 正样本含孤立端点。这是稀疏图上该采样规则的直接后果，必须和模型分数一起解释。

### 3.2 各方法排名

协议 v3、三种子平均 Standard AUC：

| 排名 | Facebook | AUC | LastFM | AUC |
|---:|---|---:|---|---:|
| 1 | Struct-LR | 0.9919 | node2vec | 0.9016 |
| 2 | GAE+Struct | 0.9909 | Katz | 0.8860 |
| 3 | L3-norm | 0.9894 | GAE+Struct | 0.8740 |
| 4 | Katz | 0.9889 | OCN | 0.8691 |
| 5 | OCN | 0.9886 | SVD-LR | 0.8643 |
| 6 | Refined-GAE-adapted | 0.9844 | Struct-LR | 0.8583 |
| 7 | RA | 0.9838 | L3-norm | 0.8479 |
| 8 | node2vec | 0.9832 | Refined-GAE-adapted | 0.8166 |
| 11 | RA / CN | — | RA 0.7709 / CN 0.7707 | |

Degree-corrected：

- Facebook：OCN 0.9792，GAE+Struct 0.9783，Struct-LR 0.9761，node2vec 0.9748，RA 0.9738。
- LastFM：node2vec 0.9015，OCN 0.8283，Katz 0.8270，Struct-LR 0.8255。GAE-dot 0.505，Refined-GAE-adapted 0.475，PA 0.445。

LastFM Standard AP 的第一名是 GAE+Struct 0.9117，不是 node2vec 的 0.9072。AUC 排名和 AP 排名并不完全相同。

只有三个种子，这里不宣称统计显著。

### 3.3 待检验问题的实际结果

1. **Facebook 上 OCN 的优势是否在 LastFM 仍存在？**  
   不存在同样的优势。LastFM Standard 上 OCN 排第 4，低于 node2vec、Katz 和 GAE+Struct。DC 上 OCN 排第 2，但仍明显低于 node2vec。

2. **node2vec 是否仍在 CN=0 组内表现突出？**  
   是。Facebook Standard CN=0 上 node2vec 0.9140，OCN 0.8951，Refined-GAE-adapted 0.9088，RA 0.5000。LastFM Standard CN=0 上 node2vec 0.8111，高于 OCN 0.7246 和 Refined-GAE-adapted 0.7190。

3. **RA 在更稀疏的社交网络中是否仍强？**  
   否。LastFM Standard 上 RA 只有 0.7709，低于 PA 的 0.7921，也远低于 Katz、L3 和 node2vec。Facebook 上 RA 仍是强启发式。

4. **Refined-GAE 的收益是否稳定？**  
   不稳定。Facebook 上它高于普通 GAE-dot。LastFM Standard 上它只有 0.8166，低于多种启发式；DC 上降到 0.475。去掉含孤立端点的候选后，LastFM DC 上 Refined-GAE-adapted 仍约 0.50，因此失败不只由孤立点造成。

5. **结构差异是否伴随排名变化？**  
   同时出现了这些变化：LastFM 更稀、聚类更低、CN=0 更多，方法排名也明显重排。这是共现，不是已经识别出的单一结构原因。

跨网络比较应看各数据集内部排名和方法差值，而不是直接比较两个数据集的绝对 AUC。Facebook 上多数方法 AUC 都在 0.98 附近，LastFM 上整体更低，这与任务难度变化一致。

图：`figures/dataset_structure.png`，`figures/cross_dataset_rankings.png`，`figures/cross_dataset_degree_bias.png`，`figures/cross_dataset_cn_groups.png`。

---

## 4. 结构能力分析

### 4.1 Top-K 排名核查

两个数据集、三个种子、两种 setting 的候选都满足：canonical 无向边、无重复、正负标签数量匹配、分数有限。没有发现分数与节点对错位。

Facebook 和 LastFM 的 Standard Top-100 Precision 大多接近 1，属于指标饱和。此时“独有正确边更多”不能直接解释为总体性能更强。

在协议 v3 下，Facebook Standard Top-100 平均重合：

- node2vec 与 OCN：0.000
- node2vec 与 Struct-LR：0.000
- OCN 与 RA：0.003
- OCN 与 Struct-LR：0.003
- RA 与 Struct-LR：0.543

LastFM 上重合略高，但 node2vec 与 Refined-GAE-adapted 仍为 0.000，node2vec 与 OCN 为 0.017。

第一轮已经观察到的低重合，在修正 OCN 评价上下文并完成对齐检查后仍然存在。它不是单纯的排序实现错误。

### 4.2 高排名边的结构画像

Standard Top-100、三种子平均：

| 数据集 | 方法 | CN | 端点度 u | 度比 | 同社区比例 |
|---|---|---:|---:|---:|---:|
| Facebook | node2vec | 4.77 | 11.08 | 1.87 | 1.00 |
| Facebook | OCN | 23.35 | 60.69 | 1.58 | 1.00 |
| Facebook | RA | 33.93 | 283.22 | 8.00 | 0.80 |
| Facebook | Struct-LR | 57.82 | 248.05 | 3.72 | 0.86 |
| Facebook | Refined-GAE-adapted | 20.98 | 415.64 | 33.74 | 0.78 |
| LastFM | node2vec | 1.46 | 5.36 | 3.02 | 0.94 |
| LastFM | OCN | 3.65 | 22.40 | 3.55 | 0.97 |
| LastFM | RA | 7.87 | 29.49 | 2.85 | 1.00 |
| LastFM | Struct-LR | 10.30 | 41.12 | 2.24 | 1.00 |

这些高排名集合即使 Precision 都接近 1，结构画像也不同。node2vec 更常给出低 CN、低度、同社区的边；RA 和 Struct-LR 更常给出高 CN、高度边；Facebook 上 Refined-GAE-adapted 的高度比尤其大。OCN 介于两者之间，并不复制 RA 的高 CN 集合。

不能排除的其他解释：候选难度、度数分布和饱和的 Top-100 都会影响这些画像。结构特征只来自 Structure Graph。不连通节点对的最短路记为不可达；本轮 Top-100 平均最短路接近 2，因为这些高排名边大多已有共同邻居或很短路径。

图：`figures/topk_structural_distributions.png`。表：`topk_structure/topk_structural_profiles.csv`，`topk_structure/unique_correct_edge_profiles.csv`。

### 4.3 CN × Community

这是分层相关分析，不是社区机制的因果识别。

Facebook Standard 中，CN=0 且跨社区的平均样本约为 61 正 / 7774 负；CN≥3 且社区内约为 7612 正 / 124 负。社区内外差异与 CN 分布高度重合，这一点与第一轮一致。

在相同 CN=0 区间内：

- Facebook 跨社区：OCN 0.805，node2vec 0.768，Struct-LR 0.714。
- Facebook 社区内：OCN 0.823，node2vec 0.772，Struct-LR 0.778。
- LastFM 跨社区：node2vec 0.705，OCN 0.594，Struct-LR 0.556。
- LastFM 社区内：OCN 0.778，Struct-LR 0.773，node2vec 0.667。

LastFM Standard 的 CN=1–2 跨社区、以及 CN≥3 的多数交叉组，负样本少于 5，报告为 NA。LastFM Standard CN≥3 整组也因负样本过少记为 NA。

---

## 5. OCN 机制消融

论文第 7.2 节的定义是：

- OCN-Orth：去掉 normalizedCN 对权重的影响，保留正交化。
- OCN-normalizedCN：保留 normalizedCN，去掉正交化。
- Full OCN：两者同时使用。

协议 v3、三种子平均 AUC：

| 数据集 | 设置 | OCN-Orth | OCN-normalizedCN | Full OCN |
|---|---|---:|---:|---:|
| Facebook | Standard | 0.9904 | 0.9881 | 0.9886 |
| Facebook | DC | 0.9779 | 0.9787 | 0.9792 |
| LastFM | Standard | 0.8799 | 0.8740 | 0.8691 |
| LastFM | DC | 0.8432 | 0.8305 | 0.8283 |

Facebook Standard CN=0：Orth 0.9206，normalizedCN 0.9089，Full 0.8951。

在本轮两个网络和协议 v3 下，完整组合没有稳定优于只保留一个组件的变体。正交化与归一化的互补收益没有在总体 AUC 上得到支持。

测试候选上，Facebook 的逐边 CN1 总量与 CN2 总量 Pearson 相关约 0.96，LastFM 约 0.89。列归一化后稀疏内积明显下降。相关下降不能单独证明机制有效，本轮预测结果也没有显示 Full OCN 因此获得稳定额外收益。

参数量在相同 hidden size 下相同；实际参数量会因验证集选中的 hidden size 而不同。详见 `ocn_ablation/ocn_ablation_findings.md`。

---

## 6. 观测不完整性实验

缺边比例在查看测试结果前冻结：从原 60% Structure Graph 再保留 75% 边。Facebook 保留 39705 条，LastFM 保留 12512 条。监督、验证、测试正边和测试候选保持不变。

Node-centric 先选 20% 节点，并优先删除这些节点的关联边。本轮所有种子上，需要删除的边都能从这些关联边中取足，没有再删非关联边。

结构变化：

- Facebook 孤立点从约 52–56 升到 Uniform 约 105、Node-centric 101–160。
- LastFM 孤立点从约 933–967 升到约 1547–1722。
- Standard 候选 CN=0 比例上升：Facebook 从约 0.47 到约 0.50–0.52；LastFM 从约 0.72 到约 0.78–0.80。

Standard AUC 相对完整 Structure Graph 的平均下降：

| 数据集 | 条件 | RA | node2vec | Refined-GAE-adapted | OCN | Struct-LR | GAE-dot |
|---|---|---:|---:|---:|---:|---:|---:|
| Facebook | Uniform | 0.0170 | 0.0015 | 0.0032 | 0.0013 | 0.0034 | 0.0110 |
| Facebook | Node-centric | 0.0275 | 0.0022 | 0.0079 | 0.0021 | 0.0072 | 0.0176 |
| LastFM | Uniform | 0.0619 | 0.0210 | 0.0125 | 0.0237 | 0.0400 | 0.0121 |
| LastFM | Node-centric | 0.0666 | 0.0289 | 0.0214 | 0.0309 | 0.0507 | 0.0162 |

Node-centric 的下降通常略大于 Uniform，但差距不大。Facebook 上 RA 的下降大于 node2vec 和 OCN；LastFM 上 RA 和 Struct-LR 下降更明显。这些结果只说明可见结构变少、且缺失模式改变后，各方法的综合表现如何变化。它们不能自动归因于某个模型的抗噪机制。

图：`figures/missingness_robustness.png`。

---

## 7. 对研究问题的最终回答

### RQ1 Evaluation Reliability

**数据证据。** P0 的 Test A–E；第一轮 checkpoint 重载；协议 v3 重评分；Standard / DC 配对分数。

**观察。** 其他方法的分数可复现。OCN 在固定 checkpoint 下仍对候选顺序、batch size 和候选组成敏感。协议 v3 消除了同一正边在两种 setting 间的分数差，并改变了 Facebook Standard 排名。

**支持的结论。** 在修正负采样偏置之后，排名仍可能被 OCN 的评价上下文改变。第一轮 Facebook Standard 上 OCN 第一的结论，不能在未声明 batch 上下文的情况下当作最终排名。

**不能排除的其他解释。** 官方 OGB Hits@K 流程与本项目候选集 AUC 不同；若评价目标改回官方分批 Hits@K，数字会再次变化。协议 v3 是本项目为可重复配对比较选择的上下文，不是官方唯一合法推理。

### RQ2 Structural Information

**数据证据。** Top-K 对齐检查、重合度、结构画像、CN 分组和 CN×社区交叉表。

**观察。** 多个方法 Standard Top-100 Precision 接近 1，但高排名边几乎不重合。node2vec 的高排名边 CN 和度数更低；RA / Struct-LR 更高。CN=0 时 RA 无区分力，node2vec 仍明显高于随机。

**支持的结论。** 总体 AUC 接近的方法，可以对明显不同的候选关系给出高排名。这种互补在 Facebook 和 LastFM 上都看得到。

**不能排除的其他解释。** Top-100 饱和、度数差异和候选难度都能造成画像差别。低重合本身不证明某个方法捕捉了特定社会机制。

### RQ3 Higher-order Mechanism

**数据证据。** 按论文定义重训的三个 OCN 变体；CN 分组；跨阶相关统计。

**观察。** 协议 v3 下，Full OCN 没有在两个数据集上稳定超过 OCN-Orth 或 OCN-normalizedCN。CN1 与 CN2 高度相关，归一化后内积下降。

**支持的结论。** 本轮结果不支持“正交化加归一化共同解释了 OCN 优势”这一强表述。Facebook 第一轮看到的 OCN 优势，至少有一部分与评价上下文有关。

**不能排除的其他解释。** 验证选参仍用 batch=1024，测试用协议 v3；官方 OGB 任务与本项目不同；OCN-3 未跑。这些因素都可能改变组件比较。

### RQ4 Generalization and Robustness

**数据证据。** LastFM 全方法比较；CN=0 与稀疏结构统计；Uniform / Node-centric 缺边实验。

**观察。** LastFM 上 node2vec 排名第一，RA 不再强，Refined-GAE-adapted 明显变弱，OCN 不再领先。缺边后多数方法下降，LastFM 上 RA 和 Struct-LR 下降更大；node2vec 在 LastFM 缺边后仍保持最高 Standard AUC。

**支持的结论。** 第一轮 Facebook 排名不能直接外推到 LastFM。CN=0 上 node2vec 的相对优势在两个网络上都还在。缺边实验表明，保持测试任务不变时，减少可见结构边会改变部分方法的相对下降幅度。

**不能排除的其他解释。** LastFM 更稀、CN=0 更多、Structure Graph 更碎，这些因素同时变化。缺边实验使用了完整图上选定的超参数，不是每个缺失条件重新搜索。两个网络仍不足以代表全部社交网络。

---

## 8. 路径索引

- 审计：`analysis/phase2/audit/`
- 数据：`analysis/phase2/datasets/`
- 预测：`analysis/phase2/predictions/`
- 跨网络：`analysis/phase2/cross_dataset/`
- Top-K：`analysis/phase2/topk_structure/`
- 消融：`analysis/phase2/ocn_ablation/`
- 缺边：`analysis/phase2/missingness/`
- 图：`analysis/phase2/figures/`
- 清单：`analysis/phase2/run_manifest.json`
