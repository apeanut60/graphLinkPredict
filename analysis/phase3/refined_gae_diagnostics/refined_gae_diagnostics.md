# Refined-GAE-adapted 异常诊断

本文件只根据冻结 checkpoint 诊断和训练负采样控制实验写结论。模型名称保持 `Refined-GAE-adapted`。

## 1. 需要解释的现象

第二轮 LastFM：Standard AUC 0.8166，DC AUC 0.475。第三轮在最终候选上复现了同一方向：

- Standard 0.8166
- DC 0.4748
- DM 0.4972

DM 已经让正负样本的端点度数分布几乎重合，并且 PA 的 DM AUC 为 0.5000。因此，LastFM 上 Refined-GAE-adapted 的崩溃不能只用“DC 抽不到孤立端点”解释。

## 2. 分数与度数

正负样本分开统计后：

- LastFM 上，Refined-GAE-adapted 和 GAE-dot 的分数与度数乘积高度相关，正例和负例都如此。DC 负例上，Refined 分数与度数乘积的 Spearman 约 0.96。
- Facebook 上，同一模型的正例分数仍与度数乘积相关，但负例相关弱得多。
- node2vec 分数与度数乘积的相关明显更弱。

混合正负样本后的相关不能直接解释成机制。分层结果支持：LastFM 上这两个 GAE 类模型的排序大量跟随度数；当负样本度数被抬高或匹配后，这种排序不再能分开正负边。

## 3. 表示范数

LastFM 上，Refined-GAE-adapted 的节点表示范数与结构图度数 Spearman 约 0.66，Pearson 约 0.90。但该模型的实际预测头是 Hadamard MLP，不是纯内积，因此范数相关不能直接等同于最终分数公式。

诊断里把 cosine 只作为独立分析量，不把它写成原模型输出。

## 4. 训练负采样控制

控制实验固定结构图、训练正边、架构、预算和验证规则，只改训练负例。训练 DM 只使用监督训练正边的端点度数。

LastFM 三种子平均：

| 训练协议 | GAE-dot DC test | GAE-dot DM test | Refined DC test | Refined DM test |
|---|---:|---:|---:|---:|
| Standard train | 0.505 | 0.528 | 0.475 | 0.497 |
| DC train | 0.540 | 0.493 | 0.667 | 0.622 |
| DM train | 0.749 | 0.750 | 0.571 | 0.562 |

解释：

- GAE-dot 在改用 DM 训练负例后，LastFM DC/DM 测试 AUC 从约 0.50 恢复到约 0.75。训练负样本分布与 GAE-dot 退化存在实验上的关联。
- Refined-GAE-adapted 在 DC 训练后，DC 测试 AUC 从 0.475 升到 0.667，有部分恢复；但 DM 训练后 DM 测试仍只有约 0.562，且 Standard 测试从 0.816 降到约 0.548。
- 因此，不能把 Refined-GAE-adapted 的 LastFM 崩溃完全归结为与 GAE-dot 相同的训练负采样问题。

## 5. 得到支持、被削弱、仍无法判断的解释

得到支持：

- LastFM 上 GAE-dot / Refined-GAE-adapted 的分数与度数高度同向。
- 只改变训练负采样，就能显著改变 GAE-dot 的 DC/DM 表现。
- 孤立端点支持集不一致不是 Refined 崩溃的充分解释，因为 DM 下它仍接近随机。

被削弱：

- “只要评价负采样改成 DM，Refined-GAE-adapted 就会恢复”这一说法。冻结的 Standard 训练模型在 DM 上仍约 0.497。
- “表示范数偏置已经单独解释了全部现象”。预测头不是纯内积，且训练负采样控制显示 GAE-dot 与 Refined 的恢复模式不同。

仍无法判断：

- Refined-GAE-adapted 在 LastFM 上是否还受到稀疏消息传播、MLP 预测头或选参过程的独立影响。
- 官方 Refined-GAE 在相同协议下是否会出现同样崩溃。当前环境不能运行官方实现。
