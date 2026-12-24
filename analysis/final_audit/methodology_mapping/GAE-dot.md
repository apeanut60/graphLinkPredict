# GAE-dot

- 论文：Kipf & Welling, Variational Graph Auto-Encoders, arXiv:1611.07308。本次打开原文：非概率 GAE 为式 (4) \(\hat A=\sigma(ZZ^\top)\)，\(Z=\mathrm{GCN}(X,A)\)；无特征时用单位阵代替 \(X\)。
- 本项目：两层无特征 GCN，隐维/嵌入维 48，点积解码。代码 `analysis/lp_analysis/models.py` 第 45–59、62–95 行。
- 训练：Adam lr=0.01，最多 80 epoch，patience 12，验证 Standard AUC 选点。
- 分数：`GAE-dot = (z_u * z_v).sum()`，即点积，不是 sigmoid 概率。
- 忠实度：featureless GAE adaptation，不是论文 Cora 设定的逐项复现。
