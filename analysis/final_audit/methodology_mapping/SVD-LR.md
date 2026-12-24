# SVD-LR

- 实现：对 Structure Graph 邻接矩阵做 randomized SVD，嵌入 `u * sqrt(s)`，边特征为 Hadamard 积，再接 StandardScaler + LogisticRegression。
- 代码：`analysis/lp_analysis/models.py` 第 24–32、118–125、148–150 行。
- 配置：`DIM=48`，`n_iter=5`，`random_state=seed`，逻辑回归 `C=1`。
- 忠实度：项目浅层基线。
- 来源：截断 SVD 嵌入；外部论文公式编号 Unverified。
