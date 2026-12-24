# 社交网络链路预测比较研究：第三轮最终 Findings

本文只报告第三轮实际计算得到的结果。第一轮结果仍在 `analysis/phase1_v2/`，第二轮结果仍在 `analysis/phase2/`，更早的 notebook 结果仍在 `results/facebook/`，均未被覆盖。第三轮主输出在 `analysis/phase3/`。

最终评价协议见 `audit/evaluation_protocol_final.md`。主结果表只收录最终协议：非 OCN 方法使用既有 checkpoint 在冻结候选上重评分；OCN 使用最终验证协议重选的 checkpoint，并在预先冻结的 Context B 上评分。第一轮 `batch=1024`、第二轮协议 v3、以及 `OCN-reference-context` 只作为历史或敏感性对照。

三种子结果与五种子结果分开报告。五个随机划分来自同一原始网络，不是五个独立社交网络。本文不宣称统计显著。

---

## 1. 最终实验协议

### 1.1 数据与划分

- Facebook Social Circles：4039 节点，88234 条无向边。
- LastFM Asia：7624 节点，27806 条无向边；只使用拓扑。
- 划分：`np.random.default_rng(seed)`，60% Structure Graph / 20% 监督正边 / 10% 验证正边 / 10% 测试正边。
- 原种子：42, 66, 328。预先冻结的新增种子：123, 2026。

第二轮已记录的结构差异仍然成立：Facebook 平均度 43.69、聚类系数 0.606；LastFM 平均度 7.29、聚类系数 0.219。LastFM Structure Graph 有大量孤立点。seed 42 上，LastFM 测试正边约 11.7% 含孤立端点。

### 1.2 方法

启发式与浅层模型：PA、CN、RA、L3、L3-norm、Katz、SVD-LR、Struct-LR。  
表示学习与 GNN：node2vec、GAE-dot、GAE-LR、GAE+Struct、Refined-GAE-adapted、OCN。

当前环境不能直接运行官方 OCN / Refined-GAE 脚本，因为缺少 CUDA、DGL、PyG 和 `torch_sparse`。正式名称继续使用适配实现。`OCN-Base` 是本项目额外构造的控制变体，不是原论文模型。困难负样本实验受 HeaRT 启发，但没有复现官方 HeaRT 协议，因此不称为 HeaRT benchmark。

### 1.3 评价协议

- **Standard**：均匀负采样。
- **Degree-corrected（DC）**：`P(v) ∝ d_train(v)`，孤立点概率为 0。
- **Degree-matched（DM）**：方案 A，按无序度数对 `(d_min, d_max)` 匹配；度数 0 单独成桶。DC 与 DM 是两种协议。
- **Hard-CN / Hard-Path**：按锚点匹配 CN 或最短路径分组，并尽可能匹配另一端点度数。

训练主比较仍使用 Standard 训练负例。训练负采样控制实验单独改变 GAE-dot 与 Refined-GAE-adapted 的训练负例。

### 1.4 验证与 OCN 上下文

- 主选参指标：Validation Standard ROC-AUC。
- 验证上下文：预先冻结的 Validation Standard / DC / DM 无标签并集。
- 主测试上下文 **Context B**：预先冻结的 Standard、DC、DM、Hard-CN、Hard-Path 候选去重并集。
- Context A：第二轮协议 v3，即 Standard 与 DC 并集。
- Context C：`OCN-reference-context`，与官方在目标候选集上自行计算列和的定义不完全等价。

### 1.5 指标

全局 ROC-AUC 与 AP；CN 分组和 CN×Community，每组至少 10 个正例和 10 个负例，否则记 NA；困难候选局部排序使用平均排名处理同分；AUC 按 CN 组做 3×3 分解。

---

## 2. RQ1：Evaluation Reliability

研究问题：链路预测模型的高分和相对排名在多大程度上依赖负采样、候选难度及推理上下文？

### 2.1 DM 匹配质量

五个种子上 DM 覆盖率都是 1.000，匹配失败率为 0。没有静默回退到均匀随机负采样。

五个种子平均：

| 数据集 | 候选 | 含孤立端点比例 | 度数乘积均值 | 相对正边的 KS（度数乘积） | Wasserstein | SMD |
|---|---|---:|---:|---:|---:|---:|
| Facebook | 正边 | 0.0023 | 4354.3 | — | — | — |
| Facebook | DM | 0.0023 | 4353.0 | 0.0004 | 2.46 | -0.0002 |
| Facebook | DC | 0.0000 | 3534.9 | 0.137 | 1268.3 | -0.139 |
| Facebook | Standard | 0.0254 | 648.5 | 0.508 | 3705.7 | -0.903 |
| LastFM | 正边 | 0.1169 | 221.0 | — | — | — |
| LastFM | DM | 0.1169 | 221.0 | 0.0004 | 0.148 | -0.0000 |
| LastFM | DC | 0.0000 | 238.0 | 0.138 | 23.70 | 0.033 |
| LastFM | Standard | 0.2331 | 18.14 | 0.499 | 202.9 | -0.581 |

LastFM 上，DM 负例的孤立端点比例与正边一致；DC 负例的孤立端点比例仍为 0。这说明 DM 实现了比 DC 更严格的端点度数支持集匹配。数据：`negative_sampling/degree_matching_quality.csv`，`degree_matching_joint_distribution.csv`，`degree_matching_diagnostics.md`。

### 2.2 PA 在三种负采样下的变化

五个种子平均 AUC：

| 数据集 | Standard | DC | DM |
|---|---:|---:|---:|
| Facebook PA | 0.8305 | 0.5378 | 0.5000 |
| LastFM PA | 0.7905 | 0.4407 | 0.5000 |

DM 没有为了让 PA 接近 0.5 而回调规则。PA 在 DM 上失去基于度数乘积的判别能力，这与匹配质量诊断一致。LastFM DC 上 PA 低于 0.5，与孤立端点支持集不一致的方向相符。

### 2.3 主方法在 Standard / DC / DM 下的变化

五个种子平均 AUC，最终协议：

Facebook：

| 模型 | Standard | DC | DM |
|---|---:|---:|---:|
| Struct-LR | 0.9922 | 0.9766 | 0.9641 |
| GAE+Struct | 0.9912 | 0.9783 | 0.9668 |
| OCN | 0.9900 | 0.9829 | 0.9742 |
| node2vec | 0.9834 | 0.9755 | 0.9668 |
| Refined-GAE-adapted | 0.9845 | 0.9725 | 0.9607 |
| RA | 0.9843 | 0.9744 | 0.9643 |
| CN | 0.9820 | 0.9645 | 0.9514 |

LastFM：

| 模型 | Standard | DC | DM |
|---|---:|---:|---:|
| node2vec | 0.9042 | 0.9047 | 0.9032 |
| Katz | 0.8850 | 0.8251 | 0.8335 |
| GAE+Struct | 0.8726 | 0.7593 | 0.7668 |
| OCN | 0.8600 | 0.8255 | 0.8298 |
| Struct-LR | 0.8591 | 0.8260 | 0.8307 |
| Refined-GAE-adapted | 0.8153 | 0.4700 | 0.4973 |
| GAE-dot | 0.7607 | 0.5016 | 0.5260 |
| RA | 0.7692 | 0.7575 | 0.7592 |
| CN | 0.7690 | 0.7551 | 0.7573 |

Facebook 上，多数强方法从 Standard 到 DM 只下降约 0.02–0.03，排名大体保持。LastFM 上，node2vec 几乎不受 DC/DM 影响；GAE-dot 和 Refined-GAE-adapted 在 DC/DM 上接近随机。完整数字见 `tables/final_main_results.csv`。图：`figures/negative_sampling_comparison.png`。

LastFM Standard AP 的五种子平均里，GAE+Struct 为 0.9104，node2vec 为 0.9100。AUC 第一和 AP 第一仍然可以不同。

### 2.4 困难负样本

五个种子平均覆盖率：Facebook Hard-CN 至少配到 1 条负例的正边约 77.7%，配满 10 条约 34.3%；LastFM Hard-CN / Hard-Path 至少 1 条负例的覆盖率约 96%–97%。Facebook Hard-CN 正例平均 CN 约 19.8，匹配负例平均 CN 约 10.9，匹配并不完美，已记录。没有静默丢弃未匹配正边。

五个种子平均 Hard-CN AUC：

- Facebook：RA 0.7652，GAE+Struct 0.7434，Struct-LR 0.7399，OCN 0.7358，CN 0.6986，node2vec 0.6222。
- LastFM：node2vec 0.6991，L3-norm 0.6654，OCN 0.6645，Struct-LR 0.6633，CN 0.5864，Refined-GAE-adapted 0.5564。

Standard 下接近 0.98–0.99 的 Facebook AUC，在 Hard-CN 后降到约 0.62–0.77。这说明 Standard 高分有相当部分来自容易候选之间的分离。图：`figures/hard_negative_comparison.png`。

### 2.5 OCN 上下文敏感性

最终 checkpoint、原三种子：

- Facebook Context A 与 Context B 的 Standard AUC 相差不到 0.001，但同一候选最大绝对分数差为 7.1–9.5，Top-100 重合只有 0.12–0.22。
- LastFM Context B 的 Standard AUC 比 Context A 低约 0.008–0.011。
- 两遍分块评分与完整 Context B 评分的最大绝对差为 0。
- `OCN-reference-context` 的 AUC 与 Context B 不同：Facebook 参考集约 0.9865，LastFM 参考集约 0.8734。

OCN 的分数和 Top-K 仍然依赖候选上下文。数据：`ocn_context/ocn_context_sensitivity.csv`。

### 2.6 总体 AUC 分解

五个种子、Standard：

- Facebook 同 CN 组比较权重约 0.040，跨组约 0.960。CN 的 within excess 约 0.005，between excess 约 0.477。
- LastFM 同组权重约 0.457。node2vec within excess 约 0.144。
- Hard-CN 把 Facebook 同组权重提高到约 0.659。

Facebook 的高 AUC 主要来自不同 CN 组之间的排序，不是同组内部的细粒度判别。数据：`auc_decomposition/auc_decomposition_summary.csv`。图：`figures/auc_within_between_contribution.png`。

### 2.7 RQ1 小结

评价协议会改变绝对分数，也会改变部分相对关系。PA 的 Standard 高分高度依赖负采样；OCN 的 Top-K 依赖上下文；Standard Top-K Precision 对多数强方法已经饱和。最终报告降低 Standard Top-K 的证据权重。

---

## 3. RQ2：Structural Information

研究问题：不同方法分别擅长预测哪些结构条件下的关系？

### 3.1 CN 分组

五个种子、LastFM Standard：

- CN=0：node2vec 0.817，Refined-GAE-adapted 0.717，OCN 0.710，Struct-LR 0.697，CN 0.500。
- CN=1–2：Struct-LR 0.748，OCN 0.704，CN 0.627，node2vec 0.599。该组平均负例约 16.6，刚过最小样本阈值。
- CN≥3：平均负例不足 10，记 NA。

node2vec 在 LastFM CN=0 正边上仍明显强于显式 CN。Facebook 上多数测试正边 CN 较高，CN=0 组内 node2vec 仍有判别力，但总体 AUC 仍被跨组比较主导。数据：`tables/final_cn_group_results.csv`。

### 3.2 CN × Community

统一阈值后，LastFM 多个 CN×Community 格子因负例不足记为 NA。可报告的 LastFM Standard CN=0 上，node2vec 的 intra/inter AUC 大约在 0.67–0.71。Facebook Standard 上，node2vec 在 CN≥3 组内 AUC 约 0.61–0.65，低于其总体 0.98。社区标签是 Louvain 检测结果，不是真实社会群体。数据：`robustness/cn_community_results.csv`。

### 3.3 Top-K 结构画像

第三轮改用对称度数统计量。原三种子、Top-100 Precision：

- Facebook / LastFM Standard：多数强方法仍接近 1。
- Facebook Hard-CN：Struct-LR 0.997，RA 0.980，OCN 0.517，node2vec 0.337。
- LastFM Hard-CN：Struct-LR 0.743，RA 0.683，node2vec 0.307，OCN 0.173。

全局 AUC 下降后，部分方法的 Top-100 仍然很高。Top-K 饱和与全局可分性不是同一件事。数据：`robustness/topk_structure_profiles.csv`。

### 3.4 学习型表示的增量

三种子、统一逻辑回归头：

- Facebook Standard：Struct-LR-control 0.9919；node2vec+Struct 增量 +0.0026；GAE 与 Refined-GAE 表示的增量为负。
- LastFM Standard：node2vec+Struct 相对 Struct 增量 +0.0574。
- LastFM DC/DM：node2vec 增量仍约 +0.07；GAE / Refined-GAE 表示与结构特征融合后低于单独的 Struct-LR-control。
- Facebook Hard-CN：node2vec 单独只有 0.6192，但 node2vec+Struct 相对 Struct 增量 +0.0164。

这些增量只说明在指定预测头和特征集合下存在可观察增益，不是信息论意义上的独立信息量。数据：`feature_fusion/embedding_incremental_gain.csv`。图：`figures/embedding_incremental_gain.png`。

### 3.5 困难候选下的方法差异

匹配 CN 后，Facebook 上 RA 仍高于 CN，但两者都明显低于 Standard。OCN 在 Facebook Hard-CN 上高于 CN，说明它不只是复述共同邻居计数；它没有超过 RA。LastFM Hard-CN 上 node2vec 仍保持相对优势。Refined-GAE-adapted 在 LastFM Hard-CN 上约 0.556，没有恢复到可用水平。

局部排序使用平均排名。Facebook Hard-CN pairwise accuracy：Struct-LR 0.707，RA 0.668，OCN 0.649，node2vec 0.581。Hits@10 只在至少 9 条匹配负例的查询上计算，Facebook Hard-CN 大约只有三分之一查询满足该条件。

---

## 4. RQ3：Higher-order Mechanism

研究问题：高阶结构方法的收益是否来自正交化、归一化及其组合？

主消融固定隐藏维度为该种子 Full OCN 在最终验证协议下选出的维度，四个变体独立早停。三种子平均。

### 4.1 Standard

- Facebook：Base 0.9899，Orth 0.9901，normalizedCN 0.9893，Full 0.9899。四个变体几乎重合。
- LastFM：Base 0.8788，Orth 0.8794，normalizedCN 0.8657，Full 0.8593。Full 低于另外三个变体。

LastFM Standard 配对效应：正交化在无 normalizedCN 时约 +0.0006，在有 normalizedCN 时约 -0.0064；normalizedCN 在无正交化时约 -0.0131，在有正交化时约 -0.0201；交互对比约 -0.0070。

### 4.2 困难候选与 CN 分组

Facebook Hard-CN：normalizedCN 0.7424，Full 0.7341，Base 0.6557，Orth 0.6548。这一设置下 normalizedCN 的收益更明显，正交化没有稳定增益。

LastFM Standard CN=0：Base / Orth 约 0.741–0.742，Full 约 0.706。Full 在 LastFM 上的劣势也出现在 CN=0 组。

### 4.3 解释边界

- 这些差值是指定指标上的配对实验差，不是普遍数学协同的证明。
- 本轮没有做四个变体各自的大规模独立超参数搜索。
- Full OCN 没有在两个数据集上稳定占优。补上 Base 之后，第二轮“Full 未稳定超过 Orth 和 normalizedCN”的方向仍然成立。
- 关闭 normalizedCN 不等于删除全部归一化。

数据：`ocn_factorial/ocn_factorial_ablation.csv`，`ocn_component_effects.csv`。图：`figures/ocn_factorial_ablation.png`，`figures/ocn_component_effects.png`。

计算成本：Facebook Full OCN 约 65.1 万参数，LastFM 因 seed 66 选用 hiddim 64，平均约 91.4 万参数。Context B 推理包含高阶 CN 构造，Facebook 约 0.66 秒，LastFM 约 0.12 秒。node2vec 超参搜索是本轮最贵的训练步骤：Facebook 额外种子平均约 339 秒，LastFM 约 576 秒。

---

## 5. RQ4：Generalization and Robustness

研究问题：不同方法的结构偏好和评价敏感性是否在不同社交网络及结构缺失条件下保持？

### 5.1 跨网络排名

五个种子、Standard AUC：

- Facebook 前几名仍是 Struct-LR、GAE+Struct、OCN、L3-norm、Katz。
- LastFM 第一仍是 node2vec 0.9042，其后是 Katz 0.8850 和 GAE+Struct 0.8726。

Facebook 上 Struct-LR 在五个种子都高于最终 OCN，配对差均值 0.0022。LastFM 上 node2vec 在五个种子都高于 Struct-LR，配对差均值 0.0451。这些是同一网络上的划分重复，不是独立网络重复。

最终协议下，Facebook seed 66 的 OCN Standard AUC 从历史 checkpoint 的 0.9858 变为重选后的 0.9902。验证协议改变后，个别种子的 checkpoint 会变。LastFM 重选后的 Context B 分数与历史 checkpoint 在 Context B 上的分数非常接近，但都低于第二轮协议 v3 的 0.8691。

### 5.2 Refined-GAE-adapted 异常

五个种子、LastFM：Standard 0.8153，DC 0.4700，DM 0.4973。DM 已经匹配孤立端点后，该模型仍接近随机。

得到支持的解释：

- LastFM 上 Refined-GAE-adapted 和 GAE-dot 的分数与度数乘积高度相关。DC 负例上，Refined 分数与度数乘积的 Spearman 约 0.96。
- 只改变训练负采样，就能把 GAE-dot 的 LastFM DC/DM 测试 AUC 从约 0.50 恢复到约 0.75。
- 孤立端点支持集不一致不是充分解释。

被削弱的解释：

- “只要评价改成 DM，冻结的 Standard 训练模型就会恢复。”DM 测试上它仍约 0.497。
- “表示范数偏置已经单独解释全部现象。”该模型预测头是 Hadamard MLP，不是纯内积；训练负采样控制中，Refined 与 GAE-dot 的恢复模式不同。

仍无法判断：稀疏消息传播、MLP 预测头、选参过程，以及官方实现是否会出现同样崩溃。

训练负采样控制矩阵见 `refined_gae_diagnostics/train_test_sampling_matrix.csv`。图：`figures/train_test_sampling_matrix.png`。

### 5.3 非均匀缺边

第二轮 Uniform / Node-centric 结果保留为协议 v3 辅助结果。第三轮补充了绝对 AUC、下降量和逐种子差值。历史 OCN 缺边 checkpoint 另在 Context B 下重评分，并只与同一历史完整图 checkpoint 比较。不得用旧协议缺边分数减去新协议完整图分数。数据：`robustness/missingness_absolute_and_drop.csv`，`missingness_ocn_context_b_rescore.csv`。

### 5.4 五种子稳定性

关键方法的 Standard / DC / DM / Hard 结论在新增种子 123 和 2026 上保持同一方向：

- PA 的 DM AUC 仍为 0.5000。
- LastFM node2vec 仍约 0.90，且 DC/DM 几乎不变。
- LastFM Refined-GAE-adapted 在 DC/DM 上仍接近随机。
- Facebook Hard-CN 上 RA 仍高于 node2vec。

OCN 因子消融、特征融合和训练负采样控制仍是三种子实验，不与五种子主表混排。

---

## 6. 研究结论分级

### Supported

1. **DM 实现了比 DC 更严格的端点度数匹配，并且 PA 在 DM 上失去度数乘积判别力。**  
   实验：P0。数值：五个种子 DM 覆盖率 1.000；LastFM DM 孤立端点比例与正边同为 0.1169；PA DM AUC 0.5000。文件：`negative_sampling/degree_matching_quality.csv`。适用：本轮冻结的方案 A。不能排除：其他匹配规则会给出不同的残余偏置。

2. **LastFM 上 node2vec 的优势不依赖 Standard 负采样，并且在 CN=0 组内仍然突出。**  
   实验：P0/P3/P6/P7。数值：五种子 Standard/DC/DM AUC 0.9042/0.9047/0.9032；CN=0 AUC 0.817；within excess 约 0.144。文件：`tables/final_main_results.csv`，`tables/final_cn_group_results.csv`。适用：本数据、本划分、本 node2vec 适配。不能排除：其他随机游走超参或时间切分会改变幅度。

3. **Facebook Standard 高 AUC 主要来自不同 CN 组之间的排序。**  
   实验：P6。数值：同组权重约 0.040；CN within excess 约 0.005，between excess 约 0.477。文件：`auc_decomposition/auc_decomposition_summary.csv`。这是描述性分解，不是因果机制。

4. **OCN 分数依赖候选上下文。**  
   实验：P1。数值：Facebook Top-100 在 Context A/B 间重合 0.12–0.22；LastFM Context B 比 Context A 低约 0.01 AUC。文件：`ocn_context/ocn_context_sensitivity.csv`。适用：本适配实现的列归一化。不能把 Context B 说成官方默认分批推理。

5. **Full OCN 没有稳定超过更简单的消融变体。**  
   实验：P4，三种子。数值：LastFM Standard Full 0.8593，Base 0.8788，Orth 0.8794。文件：`ocn_factorial/ocn_factorial_ablation.csv`。适用：固定 hiddim 的主消融。不能排除独立大规模调参后排序变化。

### Conditional

1. **Facebook 上显式结构特征已经很强，embedding 的 Standard 增量很小。**  
   只在三种子融合实验和 Facebook Standard 下成立。Hard-CN 上 node2vec+Struct 的增量更大。

2. **normalizedCN 在困难候选上的收益更明显。**  
   主要见于 Facebook Hard-CN / Hard-Path 和 LastFM Hard-Path，不是 Standard 主表上的稳定优势。

3. **改变训练负采样可以恢复 LastFM 上 GAE-dot 的 DC/DM 表现。**  
   三种子控制实验支持这一关联。它不自动证明模型只学习了度数。

4. **Standard Top-K Precision 饱和。**  
   在 Standard 和部分 DM 设置下成立。Hard-CN 上 Top-100 不再普遍饱和。

### Not supported

1. **OCN 的完整设计在两个社交网络上都优于关闭正交化或关闭 normalizedCN 的版本。** 实验没有支持这一预期。
2. **LastFM 上 Refined-GAE-adapted 的 DC 崩溃只是因为 DC 抽不到孤立端点。** DM 匹配孤立点后，AUC 仍约 0.497。
3. **第二轮协议 v3 下的 LastFM OCN Standard 0.8691 可以直接当作最终主结果。** 最终 Context B 五种子平均为 0.8600。

### Unresolved

1. Refined-GAE-adapted 在 LastFM 上的剩余失败，有多少来自 MLP 预测头、稀疏传播或选参。
2. 官方 OCN / Refined-GAE 在相同最终协议下是否给出同样排序。
3. 若给四个 OCN 变体各自做同等规模超参搜索，组件效应是否改变。
4. DM 与 Hard negatives 作为人工候选分布，与真实未来边出现机制之间的差距。

---

## 7. 研究局限

- 只有两个真实社交网络。
- 静态随机删边不是未来好友预测。
- 已知非边不等于现实中永远不存在关系。
- DM 和 Hard negatives 仍是人工构造的候选分布。
- Facebook Hard-CN 覆盖率和 CN 匹配并不完美。
- OCN 仍然依赖候选上下文。
- Refined-GAE-adapted 和 OCN 都是适配实现。
- 随机划分数量从 3 增加到 5，仍然有限。
- 不同边之间存在统计依赖。
- 社区标签是检测结果，不是真实社会群体。
- 高阶结构特征不等同于真实超图交互。
- 缺边实验没有按最终 OCN 协议全面重训，只作为辅助对照。
- 方案 B 的锚点匹配没有作为主 DM 协议实施。
- GAE-LR 训练负采样控制未做。

---

## 8. 最终报告图表索引

| 文件 | 标题 | 研究问题 | 数据来源 | 协议 | 可以支持 | 不应做出的解释 |
|---|---|---|---|---|---|---|
| `figures/negative_sampling_comparison.png` | Standard/DC/DM AUC | RQ1 | `tables/all_final_protocol_metrics.csv` | 最终协议，含五种子 | PA 与强方法对负采样的敏感性不同 | 不能把 DM 当成真实负边总体 |
| `figures/hard_negative_comparison.png` | Standard 与困难候选 AUC | RQ1/RQ2 | 同上 | Hard-CN / Hard-Path | Standard 高分部分来自容易候选 | 不能称为官方 HeaRT 结果 |
| `figures/score_distributions.png` | DC 正负例平均分 | RQ4 | `refined_gae_diagnostics/score_distributions.csv` | DC，三种子诊断 | LastFM 上 GAE 类模型正负例均分接近 | 不能单独证明机制 |
| `figures/embedding_norm_vs_degree.png` | 表示范数与度数 | RQ4 | `embedding_norm_statistics.csv` | 冻结 embedding | LastFM Refined 范数与度数相关高 | 不能把 MLP 分数等同于内积 |
| `figures/train_test_sampling_matrix.png` | 训练/测试负采样交叉 | RQ4 | `train_test_sampling_matrix.csv` | 三种子控制 | GAE-dot 与 Refined 的恢复模式不同 | 不能证明只学习了度数 |
| `figures/ocn_factorial_ablation.png` | 2×2 消融 Standard AUC | RQ3 | `ocn_factorial_ablation.csv` | 三种子，Context B | LastFM 上 Full 不占优 | 不能称为纯架构必然结果 |
| `figures/ocn_component_effects.png` | 配对组件效应 | RQ3 | `ocn_component_effects.csv` | 三种子 Standard | LastFM 交互对比为负 | 不能解释成普遍数学协同 |
| `figures/embedding_incremental_gain.png` | embedding 相对结构特征的增量 | RQ2 | `embedding_incremental_gain.csv` | 三种子融合 | LastFM 上 node2vec 有稳定增量 | 不能解释成独立信息量 |
| `figures/auc_group_pair_heatmaps.png` | CN 组间 AUC | RQ1/RQ2 | `auc_decomposition_cells.csv` | 最终协议 | Facebook 跨组格子接近 1 | 不能忽略低样本 NA 格子 |
| `figures/auc_within_between_contribution.png` | 组内/组间超额贡献 | RQ1 | `auc_decomposition_summary.csv` | Standard | Facebook 超额 AUC 主要来自跨组 | 负贡献不能取绝对值后当占比 |

主表：`tables/final_main_results.csv`。三种子与五种子分行保存，字段 `seed_set` 区分 `original_3` 与 `all_5`。
