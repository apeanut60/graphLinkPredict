# Feature fusion

- 代码：`analysis/lp_phase3/fusion.py`。
- 结构特征：`log1p([CN, RA, L3-norm])`。
- 嵌入：冻结 node2vec / GAE / Refined-GAE-adapted 节点向量的 Hadamard 积。
- 预测头：统一逻辑回归；`C` 在 `{0.01,0.1,1,10}` 上按 Validation Standard AUC 选择。Scaler 只在训练对上拟合。
- 种子：仅原始三种子 42/66/328。
- 资产：有汇总 CSV，无逐候选预测。本次未重训，融合增量保持部分可验证。
- 汇总均值：Facebook Standard 上 node2vec 相对 Struct 增量约 +0.0026；LastFM Standard 约 +0.0574。
