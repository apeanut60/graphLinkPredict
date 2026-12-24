# OCN 组件消融

本文件只报告第二轮实际重训和重评分的结果。评价协议是固定无标签并集上下文，不是第一轮 `batch=1024` 推理。

## 1. 变体定义

对照论文第 7.2 节，而不是只按名字猜测：

- **OCN-Orth**：去掉 normalizedCN 对 k-hop CN 权重的影响，保留正交化。
- **OCN-normalizedCN**：保留 normalizedCN，去掉正交化。
- **Full OCN**：归一化与正交化同时使用，对应主模型。

三个变体使用同一编码器、同一预测头和同一参数形状。差别只在 CN 特征如何变换。Full OCN 复用已经按验证集选好的主模型 checkpoint；另外两个变体重新训练，并在相同的两个 hidden size 上按验证 AUC 选参。没有把完整模型 checkpoint 删掉一个模块后直接当作消融结果。

训练和验证仍按 batch=1024 计算验证 AUC。测试阶段统一使用协议 v3。

## 2. 总体结果

三种子平均 ROC-AUC：

| 数据集 | 设置 | OCN-Orth | OCN-normalizedCN | Full OCN |
|---|---|---:|---:|---:|
| Facebook | Standard | 0.9904 ± 0.0005 | 0.9881 ± 0.0010 | 0.9886 ± 0.0002 |
| Facebook | Degree-corrected | 0.9779 ± 0.0006 | 0.9787 ± 0.0037 | 0.9792 ± 0.0006 |
| LastFM | Standard | 0.8799 ± 0.0026 | 0.8740 ± 0.0080 | 0.8691 ± 0.0059 |
| LastFM | Degree-corrected | 0.8432 ± 0.0089 | 0.8305 ± 0.0090 | 0.8283 ± 0.0078 |

在本轮协议下，Full OCN 并不是两个数据集、两种设置中的最高者。OCN-Orth 在 Facebook Standard 和 LastFM 两种设置上都高于 Full OCN。Facebook Degree-corrected 上三者非常接近，Full OCN 略高。

只有三个种子，这里不报告显著性。

## 3. CN 分组

Facebook Standard、三种子平均：

| 变体 | CN=0 | CN=1–2 | CN≥3 |
|---|---:|---:|---:|
| OCN-Orth | 0.9206 | 0.8929 | 0.7192 |
| OCN-normalizedCN | 0.9089 | 0.8923 | 0.6740 |
| Full OCN | 0.8951 | 0.8912 | 0.7068 |

LastFM Standard 中，CN≥3 的负样本平均只有约 1 条，按预先规则记为 NA。CN=1–2 的负样本平均约 16 条，可以计算，但组内指标不稳定。CN=0 组样本更充足：OCN-Orth 0.7430，OCN-normalizedCN 0.7355，Full OCN 0.7246。

因此，至少在本轮 Facebook / LastFM 和协议 v3 下，不能把 Full OCN 的表现直接写成“正交化加归一化共同带来稳定增益”。

## 4. 社区分组

Facebook Standard 跨社区 AUC：OCN-Orth 0.9665，OCN-normalizedCN 0.9612，Full OCN 0.9564。社区内三者都在 0.91 附近。这是分层相关，不是社区机制的因果效应。LastFM 社区内负样本平均约 159，跨社区负样本更多；跨社区 AUC 明显低于社区内。

## 5. 跨阶相关

在测试候选上、不使用标签，计算 Structure Graph 的 CN1 与 CN2：

- Facebook 上，逐边 CN1 总量与 CN2 总量的 Pearson 相关约 0.961–0.963。
- LastFM 上约 0.886–0.897。
- 列归一化后，CN1 与 CN2 的稀疏内积从百万量级降到约 100。

相关下降只说明特征尺度和重叠被改变，不能单独证明正交化或归一化提高了预测。本轮预测结果也没有显示 Full OCN 稳定优于只保留其中一个组件的变体。

## 6. 成本

三个变体参数量相同，除非验证集选中了不同 hidden size。Facebook 上 OCN-Orth 平均参数量低于另外两个变体，因为选参结果不同。LastFM 上 OCN-Orth 三个种子都选中 hidden=128。训练时间：Facebook 上 Orth 约 11 s、normalizedCN 约 24 s，含两个 trial；LastFM 上两者都约 3 s。并集上下文推理都在 0.2 s 以内。Full OCN 的训练时间记为复用主模型，不重复计入。

OCN-3 未运行。原因是本轮优先完成论文第 7.2 节的 Orth / normalizedCN / Full 对照，且 LastFM 主实验已经显示高阶结构方法的收益并不自动迁移。

## 7. 解释边界

- 这些结果依赖协议 v3。若改回第一轮 batch=1024，Full OCN 的 Facebook Standard AUC 会回到约 0.995，消融排序也可能改变。
- 验证选参与测试评分使用了不同的 OCN 分批方式。这是本轮协议的一部分，必须一起报告。
- 不能从“Full 没有最高”推出正交化或归一化无效。只能说：在这两个社交网络和当前评价协议下，完整组合没有表现出稳定的额外收益。
