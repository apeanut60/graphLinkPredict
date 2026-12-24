# 稳健性修补与缺边对照

本文件记录第三轮对 Top-K 结构画像、CN×Community 和非均匀缺边的修补。主缺边结论仍以第二轮协议为辅助结果，不与最终 Context B 主表混减。

## 1. Top-K 结构画像

第二轮只用 canonical edge 的 u 端点度数。第三轮改为对称统计量：两端度数均值、最小度数、最大度数、度数乘积、度数比、是否存在孤立端点。结果见 `topk_structure_profiles.csv` 和 `topk_overlap.csv`。

原三种子、Top-100 Precision 平均：

- Facebook Standard：Struct-LR 1.000，RA 0.997，OCN 0.990，node2vec 0.997。Standard Top-K 仍然接近饱和，因此最终报告降低其证据权重。
- Facebook Hard-CN：Struct-LR 0.997，RA 0.980，Refined-GAE-adapted 0.913，OCN 0.517，node2vec 0.337。全局 AUC 下降后，部分方法的 Top-100 仍然很高，说明 Top-K 饱和与全局可分性不是同一件事。
- LastFM Standard：多数方法仍接近 1。LastFM Hard-CN：Struct-LR 0.743，RA 0.683，node2vec 0.307，OCN 0.173，Refined-GAE-adapted 0.370。

预测集合重叠只说明排序相似，不自动等于性能互补。

## 2. CN × Community

统一规则：每组至少 10 个正例和 10 个负例，否则记 NA。不使用其他种子均值填补。

LastFM Standard 上，CN=1–2 且 inter、以及 CN≥3 的多数格子因负例不足记为 NA。可报告的 node2vec 结果主要在 CN=0：inter AUC 约 0.705，intra 约 0.667。

Facebook Standard 上，node2vec 在 CN=0 intra/inter 都约 0.77；在 CN≥3 组内 AUC 降到约 0.61–0.65。这与总体 AUC 分解一致：Facebook 高分大量来自跨 CN 组分离。

## 3. 非均匀缺边

第二轮 Uniform / Node-centric 设计保持不变。`missingness_absolute_and_drop.csv` 报告缺边后的绝对 AUC、相对第二轮完整图基线的下降量，以及逐种子配对差值。

最终 OCN 主协议改为 Context B，且主 checkpoint 按冻结验证上下文重选。因此：

- 不得用旧协议缺边分数减去新协议完整图分数。
- `missingness_ocn_context_b_rescore.csv` 把历史 OCN 缺边 checkpoint 放到 Context B 下重评分，并与同一历史完整图 checkpoint 的 Context B 分数比较。
- 该表的 protocol 字段为 `historical_checkpoint_context_b`，不能并入最终主结果表。

LastFM 上，历史 OCN 在 Context B 下，seed 42 的 Uniform / Node-centric Standard 下降分别约 0.029 / 0.032。Facebook 上同一对照的下降更小，seed 66 和 328 的部分条件甚至没有下降。这些数字只描述该历史 checkpoint 与 Context B 组合。
