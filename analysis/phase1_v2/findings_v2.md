# 社交网络链路预测比较研究：第一轮修补 Findings

本文只报告本轮实际计算得到的结果。历史 notebook 结果仍在 `results/facebook/`，第一阶段分析仍在 `analysis/findings.md` 与 `analysis/exp1_degree_bias/`、`analysis/exp2_structural/`，均未被覆盖。本轮主比较全部使用同一 checkpoint 下的 Standard 与 Degree-corrected 分数。

配套路径：

- 审计：`analysis/phase1_v2/audit/`
- 模型对照：`analysis/phase1_v2/model_integration/`、`analysis/model_integration/ocn_mapping.md`
- 预测：`analysis/phase1_v2/predictions/`
- 表：`analysis/phase1_v2/tables/`
- 图：`analysis/phase1_v2/figures/`

---

## 1. 修复摘要

本轮完成了四件事。

1. **配对评价已修复。** 每个学习方法、每个 split seed 只训练一次并保存 checkpoint。Standard 与 Degree-corrected 都从该 checkpoint 打分。`checkpoint_pairing_checks.csv` 中 24 条学习模型记录全部为同一 checkpoint，重新加载后的最大绝对分数差为 0。
2. **补齐了三个缺失方法。** node2vec 为自行复现的二阶偏置游走 + skip-gram + 逻辑回归；Refined-GAE 记为 `Refined-GAE-adapted`；OCN 记为官方 `cn5` 的适配实现。没有用 GAE-dot、L3-norm 或随机嵌入冒充这些方法。
3. **在统一协议下重跑了 Exp 1 和 Exp 2。** 三个种子、两种负采样、CN 分组、社区分组、CN×社区交叉表，以及 K=100/500/1000 的 Top-K 分析都已重算。
4. **历史结果只作复核。** 启发式与 Struct-LR 仍与历史 Standard 分数一致。GAE-LR / GAE+Struct 仍不能逐位复现历史 logit，但 AUC 变化很小。详见 `refit_diagnostics.md`。

仍未完成、也不在本轮范围内的内容：第二个社交网络、OCN 内部消融、非均匀缺边、LFR 合成图、原论文 OGB 指标复现。

---

## 2. 统一实验协议

| 项目 | 取值 |
|---|---|
| 数据 | SNAP Facebook Social Circles，`data/facebook_combined.txt.gz` |
| SHA256 | `125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7` |
| 节点 / 无向边 | 4039 / 88234 |
| 划分 | 60% Structure / 20% 监督训练正边 / 10% 验证正边 / 10% 测试正边 |
| 种子 | 42、66、328 |
| Structure Graph | 每个种子 52940 条无向边 |
| 测试正边 | 每个种子 8824 条 |
| Standard 负样本 | 原 notebook 均匀节点编号采样，评价种子等于划分种子 |
| Degree-corrected 负样本 | 端点按 Structure Graph 度数加权，评价种子 `10000 + split_seed` |
| 消息传递 / 特征 / 游走 | 只使用 Structure Graph |
| 监督训练边 | 只作为标签，不加入 Structure Graph |
| 验证 / 测试正边 | 不进入训练图 |
| 模型选择 | 验证集 ROC-AUC；测试集不参与选参 |
| 指标 | ROC-AUC、Average Precision；三个种子分别计算后报告均值 ± 样本标准差 |

完整性检查见 `tables/integrity_checks_v2.csv`：三个种子、两种 setting 下，正负样本无重叠，测试负边不在完整已知边集中，测试正边不在 Structure Graph 中，每个候选集 17648 对。

与官方论文协议的主要差别：

- Refined-GAE 与 OCN 官方代码多在 OGB 划分上训练，训练正边通常属于输入图，并用 `maskinput` 去掉当前目标边。本项目的监督训练正边本来就不在 60% Structure Graph 中。
- 官方 OCN collab 命令含 `--use_valedges_as_input`。本项目测试阶段仍只使用 Structure Graph。
- 本项目指标是候选集上的 ROC-AUC / AP，不是官方 Hits@K / MRR。

---

## 3. 模型实现对照

| 方法 | 论文 | 官方代码 | 实现类型 | 参数量 | 训练耗时（本轮日志） |
|---|---|---|---|---|---|
| node2vec | Grover & Leskovec, arXiv:1607.00653 | 原计划用 PyG Node2Vec；当前环境缺 `torch_cluster` / `pyg_lib` | 自行复现，游走规则有单元测试 | 嵌入 4039×128 | 每个 trial 约 52–68 s；每 seed 6 个 trial |
| Refined-GAE-adapted | Li et al., arXiv:2411.03845 | GraphPKU/Refined-GAE `5bcf00ee42134a31995bbc7bcc5359810aa99b6c`，`train_wo_feat.py` | 官方适配 | seed 42: 599681；seed 66/328: 1363201 | 每个 trial 约 14–24 s |
| OCN | Mo et al., arXiv:2505.19719 | qingpingmo/OCN `530c142779f3039fd978e97a2e775426d9d3d49f`，`predictor cn5` | 官方适配 | seed 66: 292485；seed 42/328: 650501 | 每个 trial 约 6–14 s |
| GAE-dot / GAE-LR | 本项目原 notebook | 无独立官方仓库 | 原实现重训 | 两层 GAE，dim=48 | 约 1–2 s |
| SVD-LR / Struct-LR / GAE+Struct | 本项目原 notebook | 无 | 原实现重训 | 与第一阶段相同 | 含在 legacy 训练中 |

验证集选出的配置：

- node2vec：三个种子都选中 `dim=128, p=1, q=1`。walk length=80，walks per node=10，window=10，skip-gram epochs=5，negative=5。
- Refined-GAE-adapted：seed 42 选 hidden=128、epoch 57；seed 66 选 hidden=256、epoch 28；seed 328 选 hidden=256、epoch 35。
- OCN：seed 42 选 hiddim=128、epoch 4；seed 66 选 hiddim=64、epoch 23；seed 328 选 hiddim=128、epoch 16。

这些 Facebook 分数不是原论文 OGB 实验的复现结果。

---

## 4. 更新后的总体结果

数值来自 `tables/exp1_metrics_summary_v2.csv` 与 `tables/exp1_delta_summary_v2.csv`。图：`figures/degree_bias_performance_v2.png`，`figures/degree_bias_delta_v2.png`。

| 方法 | Standard AUC | Degree-corrected AUC | ΔAUC | Standard AP | Degree-corrected AP |
|---|---:|---:|---:|---:|---:|
| PA | 0.8314 ± 0.0026 | 0.5386 ± 0.0060 | −0.2928 ± 0.0059 | 0.8468 ± 0.0044 | 0.5654 ± 0.0091 |
| CN | 0.9815 ± 0.0007 | 0.9638 ± 0.0006 | −0.0176 ± 0.0011 | 0.9795 ± 0.0007 | 0.9526 ± 0.0019 |
| RA | 0.9838 ± 0.0007 | 0.9738 ± 0.0007 | −0.0101 ± 0.0013 | 0.9838 ± 0.0013 | 0.9709 ± 0.0016 |
| L3 | 0.9818 ± 0.0002 | 0.9458 ± 0.0007 | −0.0360 ± 0.0009 | 0.9799 ± 0.0005 | 0.9330 ± 0.0018 |
| L3-norm | 0.9894 ± 0.0006 | 0.9664 ± 0.0009 | −0.0230 ± 0.0008 | 0.9883 ± 0.0009 | 0.9556 ± 0.0019 |
| Katz | 0.9889 ± 0.0005 | 0.9683 ± 0.0011 | −0.0206 ± 0.0010 | 0.9884 ± 0.0008 | 0.9590 ± 0.0022 |
| SVD-LR | 0.9805 ± 0.0010 | 0.9671 ± 0.0010 | −0.0134 ± 0.0003 | 0.9836 ± 0.0012 | 0.9669 ± 0.0013 |
| node2vec | 0.9832 ± 0.0011 | 0.9748 ± 0.0011 | −0.0084 ± 0.0004 | 0.9770 ± 0.0015 | 0.9640 ± 0.0027 |
| GAE-dot | 0.9538 ± 0.0064 | 0.9179 ± 0.0115 | −0.0359 ± 0.0114 | 0.9490 ± 0.0083 | 0.8916 ± 0.0197 |
| GAE-LR | 0.9592 ± 0.0052 | 0.9314 ± 0.0128 | −0.0278 ± 0.0090 | 0.9543 ± 0.0075 | 0.9113 ± 0.0232 |
| Refined-GAE-adapted | 0.9844 ± 0.0015 | 0.9730 ± 0.0018 | −0.0114 ± 0.0023 | 0.9822 ± 0.0035 | 0.9628 ± 0.0031 |
| GAE+Struct | 0.9909 ± 0.0007 | 0.9783 ± 0.0008 | −0.0126 ± 0.0015 | 0.9910 ± 0.0011 | 0.9741 ± 0.0022 |
| Struct-LR | 0.9919 ± 0.0007 | 0.9761 ± 0.0010 | −0.0157 ± 0.0012 | 0.9913 ± 0.0011 | 0.9697 ± 0.0021 |
| OCN | 0.9950 ± 0.0002 | 0.9913 ± 0.0021 | −0.0036 ± 0.0023 | 0.9947 ± 0.0008 | 0.9900 ± 0.0039 |

Standard AUC 排序：OCN、Struct-LR、GAE+Struct、L3-norm、Katz、Refined-GAE-adapted、RA、node2vec、L3、CN、SVD-LR、GAE-LR、GAE-dot、PA。

Degree-corrected AUC 排序：OCN、GAE+Struct、Struct-LR、node2vec、RA、Refined-GAE-adapted、Katz、SVD-LR、L3-norm、CN、L3、GAE-LR、GAE-dot、PA。

重点方法的排名变化：

- PA 仍从可用信号变成接近随机。
- RA 从 Standard 第 7 升到 Degree-corrected 第 5，下降幅度小于 CN、L3 和普通 GAE。
- node2vec 的 Standard AUC 略低于 RA，Degree-corrected 后升到 RA 之前。它的 AUC 降幅是学习方法里较小的之一，但 Standard AP 低于 RA。
- Refined-GAE-adapted 明显高于普通 GAE-dot / GAE-LR，Standard 上略高于 RA，Degree-corrected 上略低于 RA。
- OCN 在两种 setting 下都保持最高 AUC，且 ΔAUC 最小。这是本次 Facebook 实验的观察结果，不是预先设定的结论，也不能外推到其他图。

度匹配残余：正样本端点平均度数 64.07、中位数 50；Standard 负样本 25.72 / 15；Degree-corrected 负样本 60.23 / 47。度校正后负样本度数接近正样本，但仍略低。

与第一阶段相比，旧方法的 AUC 几乎不变。变化来自评分配对修复和新模型加入，而不是改动了启发式定义。

---

## 5. 结构条件分析

CN 与社区都只由 Structure Graph 生成。组内只有单一类别时 AUC 记为 NA。本轮 Standard 与 Degree-corrected 的 CN 三组都同时含有正负样本。

### 5.1 CN 分组

Standard 平均样本数：CN=0 为正 210.7 / 负 8121.7；CN=1–2 为正 732.0 / 负 562.3；CN≥3 为正 7881.3 / 负 140.0。正负比例差异很大，组内 AP 不能直接和全候选 AP 比较。

Standard 组内 AUC：

| 方法 | CN=0 | CN=1–2 | CN≥3 |
|---|---:|---:|---:|
| CN | 0.5000 | 0.7014 | 0.8066 |
| RA | 0.5000 | 0.8872 | 0.8821 |
| node2vec | 0.9140 | 0.8511 | 0.6560 |
| GAE-dot | 0.8050 | 0.5751 | 0.7060 |
| Refined-GAE-adapted | 0.9088 | 0.8023 | 0.7686 |
| Struct-LR | 0.8814 | 0.8825 | 0.8574 |
| OCN | 0.9236 | 0.9395 | 0.9424 |
| L3-norm | 0.8817 | 0.7753 | 0.7749 |

比较：

- **RA 与 node2vec。** CN=0 时 RA 没有区分力，node2vec 仍有 0.914。CN=1–2 时 RA 高于 node2vec。CN≥3 时 node2vec 的组内 AUC 降到 0.656，低于 RA。node2vec 的整体高分并不均匀分布在所有 CN 区间。
- **GAE 与 Refined-GAE-adapted。** 三个 CN 组里，Refined-GAE-adapted 都高于 GAE-dot。CN=0 的提升最明显，从 0.805 到 0.909。
- **Refined-GAE-adapted 与 OCN。** OCN 在三组都更高。CN=1–2 和 CN≥3 的差距大于 CN=0。
- **Struct-LR 与 OCN。** CN=0 时 Struct-LR 接近 L3-norm，OCN 更高。CN≥1 时 Struct-LR 仍强，但低于 OCN。

这些结果说明：在本次 Facebook 划分上，复杂模型确实提高了共同邻居不足候选的排序，但这不等于 CN=0 就是跨社区边、弱关系或桥边。

Degree-corrected 下，CN=0 的 OCN / node2vec / Refined-GAE-adapted 仍高于 L3-norm 和普通 GAE。CN≥3 组的负样本从约 140 增加到约 457，组内 AUC 普遍下降，类别比例变化本身就会改变组内指标。

图：`figures/cn_group_performance_v2.png`。表：`tables/cn_group_metrics_v2.csv`，`exp2_structural/cn_group_counts.csv`。

### 5.2 社区内外

Standard 社区内平均 8421 正 / 746 负，跨社区平均 403 正 / 8078 负。社区内 AUC 较高的包括 OCN、RA、Struct-LR、GAE+Struct；跨社区 AUC 较高的包括 OCN、GAE+Struct、Refined-GAE-adapted、node2vec、Struct-LR。普通 GAE 的跨社区 AP 明显低于结构方法。

### 5.3 CN × Community

Standard 平均计数与正例比例：

|  | CN=0 | CN=1–2 | CN≥3 |
|---|---|---|---|
| 社区内 | 497 对，正例比例 0.301 | 922 对，0.707 | 7747 对，0.984 |
| 跨社区 | 7835 对，正例比例 0.008 | 372 对，0.214 | 274 对，0.956 |

交叉表显示，CN 分组和社区分组高度重叠：跨社区候选大多落在 CN=0，社区内候选大多落在 CN≥3。因此，第一阶段看到的社区内外性能差异，很可能部分来自共同邻居数量分布不同。这是分布上的共变，不是已经识别出的因果机制。

组内 AUC 只在正负样本都不少于 10 时报告。seed 66 的跨社区且 CN≥3 单元只有 7 个负样本，该单元全部方法记为 insufficient / NA。其余单元的关键方法平均 AUC 见 `exp2_structural/cn_community_auc.csv`。在可计算的单元里，OCN 仍然较高；CN=0 时 CN 与 RA 仍为 0.5。

图：`figures/cn_community_heatmap.png`。表：`tables/cn_community_cross_tab.csv`。

### 5.4 Struct-LR 在 CN=0 的排序

诊断见 `struct_lr_cn0_diagnostics.md`。CN=0 时 CN 与 RA 恒为 0，L3-norm 系数为正，Struct-LR 是 `log1p(L3-norm)` 的单调变换。seed 66 与 328 的 AUC 与 L3-norm 一致；seed 42 的 AUC 相差约 0.001，来自大量 L3-norm=0 并列的打破方式，而不是额外特征重新排序。没有为了让结果一致而改分数。

---

## 6. 预测互补性

Precision@K 与 Recall@K 只针对当前离线候选集，不能解释为线上推荐效果。并列分数按 source、target 升序打破。

Standard 上，多数方法的 Precision@100 仍接近 1。K 增大到 500 和 1000 后，多数方法的 Precision 仍高于 0.98，只有普通 GAE 和 node2vec 略低。PA 在 Standard 上 Precision@100 为 0.967，Degree-corrected 后降到 0.407。因此 Top-100 饱和问题在 Standard 上仍然存在；Degree-corrected 后，PA 的 Top-K 不再饱和，但多数结构方法和 OCN 的 Precision@100 仍接近 1。

Standard Overlap@100：

- CN 与 Katz：0.947
- SVD-LR 与 CN：0.043
- RA 与 node2vec：0.023
- GAE-dot 与 Refined-GAE-adapted：0.250
- Refined-GAE-adapted 与 OCN：0.030
- Struct-LR 与 OCN：0.007
- node2vec 与 OCN：0.003

node2vec 与 OCN 的 Top-100 几乎不与其他方法重合，彼此也几乎不重合。它们的独有正确边因此很多：Standard K=100 时，node2vec 平均 96.7 条，OCN 平均 94.0 条。独有正确边更多，只说明排序集合不同，不能单独证明预测能力更强。OCN 同时具有更高的全候选 AUC；node2vec 的全候选 AUC 并不高于 RA。

K 增大后，结构方法之间的重合上升，但 OCN 与 Struct-LR 的 Overlap@1000 仍只有 0.016。

图：`figures/topk_performance_v2.png`，`figures/topk_overlap_heatmap_v2.png`。表：`tables/topk_metrics_v2.csv`，`tables/topk_overlap_v2.csv`。

---

## 7. 对三个研究问题的回答

**RQ1：模型相对优势对负采样偏置有多敏感？**  
PA 对负采样最敏感。其余方法的 AUC 都下降，但幅度从 OCN 的 0.004 到普通 GAE / L3 的约 0.036 不等。相对排名有局部变化：Degree-corrected 后 node2vec 超过 RA，Struct-LR 与 GAE+Struct 互换位置。方法家族没有整体反转。不能根据本次结果说“模型越复杂，受度偏置影响越小”：普通 GAE 的降幅大于 RA，而 OCN 的降幅最小。

**RQ2：不同方法擅长哪些社交结构条件下的关系？**  
CN 与 RA 依赖共同邻居，CN=0 时没有区分力。RA 在 CN=1–2 上很强。node2vec、Refined-GAE-adapted 和 OCN 在 CN=0 上明显高于普通 GAE 和 SVD-LR。node2vec 在 CN≥3 的组内 AUC 反而偏低。社区内外差异与 CN 分布高度重叠，不能把跨社区表现直接解释成独立的社区机制。

**RQ3：显式结构利用与学习型节点表示分别提供了哪些可观察收益？**  
显式结构特征让 RA、L3-norm、Struct-LR 在高 CN 候选上保持高分。学习型表示让 SVD-LR、node2vec 和 GAE 系列在 CN=0 上仍能排序。Refined-GAE-adapted 比普通两层 GAE 更能利用这类候选。OCN 同时使用节点表示和多阶共同邻居，在本次实验中两类条件都较强。本轮没有做正交化或归一化消融，因此不能把 OCN 与其他方法的差异归因于正交化的独立作用。

---

## 8. 局限与第二轮建议

- 目前仍只有 Facebook 一个数据集，结论不能推广到社交网络整体。
- 任务是静态随机删边后的缺失边排序，不是未来关系预测。
- Degree-corrected 负样本端点度数仍略低于正样本，匹配不完全。
- node2vec、Refined-GAE、OCN 都是适配或自行复现，训练预算小于原论文大规模搜索。
- 只有三个随机划分，标准差只能描述这三次划分的波动。
- Top-K 在多数强方法上仍然饱和，AUC / 分组分析比 Top-100 更能区分方法。
- OCN 的列归一化按推理 batch 计算，这是官方实现的性质；不同 setting 的负样本组成不同，同一正边的分数可以随 batch 统计略有变化。配对比较仍使用同一 checkpoint。

第二轮应优先：

1. 在第二个真实社交网络上复验同一配对协议。
2. 做 OCN 的 Orth-only / Normalized-only 等组件消融，前提是主模型已经固定。
3. 检查非均匀缺边，而不是只做均匀随机删边。
4. 如需机制对照，再考虑 LFR 合成图；不要把合成图结果直接写成真实社交网络结论。
