# 学习型节点表示的增量贡献

本实验冻结已有节点表示，使用统一逻辑回归头。结构特征为 `log1p(CN, RA, L3-norm)`。标准化只在训练候选上拟合。这些组合是控制实验，不是新模型。

结果见 `feature_fusion_metrics.csv` 和 `embedding_incremental_gain.csv`。

## 主要观察

Facebook Standard 上，Struct-LR-control AUC 为 0.9919。node2vec+Struct 为 0.9945，增量 +0.0026。GAE+Struct 和 Refined-GAE+Struct 的增量分别为 -0.0010 和 -0.0017。在已经拥有显式结构特征后，Facebook Standard 上的 embedding 增量很小。

LastFM Standard 上，node2vec+Struct 为 0.9204，相对 Struct 的增量 +0.0574。node2vec 提供了显式 CN/RA/L3-norm 之外的可观察预测价值。

LastFM DC / DM 上，node2vec 相对 Struct 的增量仍约 +0.07；GAE 和 Refined-GAE 表示与结构特征融合后，AUC 低于单独的 Struct-LR-control。

Facebook Hard-CN 上，node2vec 单独只有 0.6192，但 node2vec+Struct 达到 0.7580，相对 Struct 增量 +0.0164。困难候选下，embedding 的增量可以比 Standard 更明显。

## 解释边界

这些增量只说明在指定预测头、训练协议和特征集合下存在可观察的预测增益，不能解释为信息论意义上的独立信息量。融合收益是否超过随机种子波动，需要结合多种子标准差一起看；本轮融合主结果使用原三个种子。
