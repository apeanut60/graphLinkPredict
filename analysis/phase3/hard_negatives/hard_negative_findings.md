# Hard-negative findings

本文件只报告第三轮实际构造和评分的困难候选结果。候选规则在查看测试指标前冻结。本实验受 HeaRT 启发，但没有复现官方 HeaRT 协议，因此不称为 HeaRT benchmark。

## 1. 覆盖率与匹配质量

见 `hard_negative_sampling_quality.csv`。

- Facebook Hard-CN：约 77%–78% 的测试正边至少配到 1 条负例，约 34% 配满 10 条。正例平均 CN 约 19.8，匹配负例平均 CN 约 10.7–11.1。匹配并不完美，因为大量高 CN 正边很难找到同等 CN 的合法非边。
- Facebook Hard-Path：约 96% 正边至少配到 1 条负例，约 82%–83% 配满 10 条。
- LastFM Hard-CN / Hard-Path：至少 1 条负例的覆盖率约 96%–98%。
- 没有静默丢弃未匹配正边。全局 AUC 使用全部测试正边和去重后的困难负边；局部排序只在成功匹配的查询上计算。

## 2. 全局 AUC

三种子、最终协议、原种子平均见 `hard_negative_global_metrics.csv` 与 `tables/final_protocol_metrics_original_seeds.csv`。

Facebook Hard-CN 上，CN 从 Standard 的 0.9815 降到 0.6982，RA 仍为 0.7652，Struct-LR 0.7410，最终 OCN 0.7341，node2vec 0.6186。RA/CN 的 Standard 优势在匹配 CN 后明显减弱，但没有完全消失。

LastFM Hard-CN 上，node2vec 仍为 0.6952，高于 Struct-LR 0.6624 和最终 OCN 0.6600。

## 3. 局部排序

局部指标使用平均排名处理同分，见 `hard_negative_local_ranking_metrics_final_ocn.csv`。

Facebook Hard-CN pairwise accuracy：Struct-LR 0.707，GAE+Struct 0.699，RA 0.669，最终 OCN 0.649，node2vec 0.581，CN 0.626。

Hits@10 只在至少 9 条匹配负例的查询上计算。Facebook Hard-CN 平均只有约 3215 条查询满足该条件，因此 Hits@10 不能代表全部正边。

## 4. 对研究问题的直接回答

1. RA、CN 的优势在匹配 CN 后减弱，但 Facebook Hard-CN 上 RA 仍高于 CN 和 node2vec。
2. node2vec 在 Facebook Hard-CN 上明显下降；在 LastFM Hard-CN 上仍保持相对优势。
3. 最终 OCN 在 Facebook Hard-CN 上高于 CN，说明它不只是复述共同邻居计数；但它没有超过 RA / Struct-LR。
4. LastFM 上 Refined-GAE-adapted 在 Hard-CN 仍约 0.557，没有恢复到可用水平。
5. Standard 下的高 AUC 和接近饱和的 Top-K Precision，有相当部分来自容易候选之间的分离。Hard-CN 后全局 AUC 明显下降，但部分方法的 Top-100 Precision 仍然很高，因此 Top-K 饱和与全局可分性不是同一件事。
