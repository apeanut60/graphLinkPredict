# OCN 候选上下文敏感性

本文件使用最终验证协议下重新选择的 OCN checkpoint。主测试上下文是预先冻结的 Context B。Context A 是第二轮协议 v3。`OCN-reference-context` 不是原始 OCN。

## 1. Context A 与 Context B

原三种子、最终 checkpoint、Standard 候选：

| 数据集 | Context A AUC | Context B AUC | Spearman | Top-100 overlap |
|---|---:|---:|---:|---:|
| Facebook seed 42 | 0.9888 | 0.9890 | 0.929 | 0.16 |
| Facebook seed 66 | 0.9908 | 0.9902 | 0.967 | 0.22 |
| Facebook seed 328 | 0.9902 | 0.9904 | 0.941 | 0.12 |
| LastFM seed 42 | 0.8682 | 0.8599 | 0.974 | 0.56 |
| LastFM seed 66 | 0.8637 | 0.8536 | 0.981 | 0.49 |
| LastFM seed 328 | 0.8753 | 0.8643 | 0.977 | 0.38 |

Facebook 上扩大上下文后，Standard AUC 变化很小，但同一候选的分数最大绝对差仍达到 7–9，Top-100 重合只有 0.12–0.22。LastFM 上 Context B 的 Standard AUC 比 Context A 低约 0.008–0.011。

因此，OCN 的排序和分数仍然依赖候选上下文。最终主比较只使用 Context B。

## 2. 独立参考上下文

三个预先冻结的无标签参考集合上，Facebook Standard AUC 平均约 0.9865，低于 Context B 的 0.9899；LastFM 参考上下文 AUC 平均约 0.8734，高于 Context B 的 0.8593。参考集合之间的 AUC 标准差小于 0.0005，但与 Context B 的分数并不等价。该方案单独命名为 `OCN-reference-context`。

## 3. 两遍分块评分

在冻结列归一化统计量和正交化 CN1 尺度之后，分块评分与完整 Context B 评分的最大绝对差为 0。工程分块不等于算法 mini-batch 重新归一化。

## 4. 验证与测试分离

验证使用预先冻结的 Validation Standard/DC/DM 并集。测试 Context B 不进入 checkpoint 选择。主选参指标是 Validation Standard ROC-AUC。
