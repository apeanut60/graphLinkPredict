# 负采样专项审计

## Standard / DC / DM

- Standard 负例无自环、无已知边、无重复，全模型共享同一冻结候选。
- DC 的定义是 `P(v)=d_train(v)/sum d_i`，零度概率为 0。它不是严格度匹配。DC 负例孤立端点比例为 0。
- DM 覆盖率 1.000，失败率 0，无静默回退。度数 0 单独成桶。LastFM DM 孤立端点比例与正边一致。
- PA 的 DM AUC 五种子均值：Facebook 0.500002，LastFM 0.500000。原因是正负例度数乘积被匹配，不是指标错位。

## Hard negatives

- 全局评价保留全部测试正边，加上去重后的困难负例。
- 局部排序按 query 计算，平均排名处理同分。
- 负例可跨 query 复用；Facebook Hard-CN 最大复用约 8–11 次。
- Facebook Hard-CN 五种子：coverage_any 0.7769，coverage_full 0.3429，正例 CN 19.77，负例 CN 10.86。正式名称：`CN-aware hard negative sampling`。

## 匹配正边子集

对照文件：`matched_positive_subset_summary.csv`。

Facebook Hard-CN、五种子 AUC：

| 协议 | 控制 | Struct-LR | RA | OCN | node2vec |
|---|---|---:|---:|---:|---:|
| Standard | full | 0.9922 | 0.9843 | 0.9900 | 0.9834 |
| Standard | 只控制正例集合 | 0.9907 | 0.9806 | 0.9883 | 0.9840 |
| Standard | 正例集合 + 负例数量 1:1 | 0.9907 | 0.9806 | 0.9883 | 0.9844 |
| Hard-CN | full | 0.7399 | 0.7652 | 0.7358 | 0.6222 |
| Hard-CN | 只控制正例集合 | 0.6867 | 0.7121 | 0.7020 | 0.6252 |
| Hard-CN | 正例集合 + 负例数量 1:1 | 0.6853 | 0.7101 | 0.7002 | 0.6253 |

只限制到 Hard-CN 成功匹配的正边后，Standard 仍然很高，Hard-CN 仍然明显下降。因此 Hard-CN 分数下降不能只解释成“丢掉了未匹配正边”。AP 在正负比例不同时不可直接横比。
