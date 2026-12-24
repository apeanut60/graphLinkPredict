# 正式方法与代码映射

本目录只根据可访问论文/官方仓库和本仓库实际代码写映射。公式编号只在本次审计中打开原文后引用。拿不到的来源标 Unverified。官方 OCN / Refined-GAE 本机未能运行，二者记为 Adapted implementation。

选中超参见 `selected_hyperparameters.csv`。主训练负例为 Standard。验证选参指标为 Validation Standard ROC-AUC。

## 共同信息边界

- Structure Graph：`analysis/lp_analysis/data.py` `split_edges`，60% 边。
- 完整已知边只进入 `known_edge_keys`，用于排除假负例。
- 启发式、SVD、node2vec、GAE 族、Refined-GAE-adapted、OCN、Louvain 都只使用 Structure Graph。

## 方法索引

| 方法 | 文件 | 忠实度 |
|---|---|---|
| PA | `PA.md` | Exact heuristic on Structure Graph |
| CN | `CN.md` | Exact heuristic on Structure Graph |
| RA | `RA.md` | Exact heuristic; isolate inverse degree = 0 |
| L3 | `L3.md` | Walk-count implementation |
| L3-norm | `L3-norm.md` | Project implementation |
| Katz | `Katz.md` | Truncated orders 2–4 |
| SVD-LR | `SVD-LR.md` | Project implementation |
| node2vec | `node2vec.md` | Adapted; official C++/Snap not run |
| GAE-dot | `GAE-dot.md` | Featureless GAE adaptation |
| GAE-LR | `GAE-LR.md` | Project head on GAE embedding |
| Refined-GAE-adapted | `Refined-GAE-adapted.md` | Adapted implementation |
| Struct-LR | `Struct-LR.md` | Project control |
| GAE+Struct | `GAE-Struct.md` | Project fusion |
| OCN | `OCN.md` | Adapted implementation |
| Feature fusion | `feature_fusion.md` | Three-seed supplementary |
| OCN 2×2 ablation | `ocn_ablation.md` | Three-seed; Base is project control |

## 关键核对

- RA 孤立点逆度数：`features.py` 第 30–32 行，`np.divide(..., where=self.d > 0)`，零度保持 0。
- L3：`rowdot(A^2, A)`，是长度为 3 的 walk 计数，不是简单路径计数。
- Katz：`beta^2 CN + beta^3 L3 + beta^4 rowdot(A^2, A^2)`，即 2–4 阶截断；`beta = 0.8 / max(1, max_degree)`。
- node2vec：10 个种子全部选中 `dim=128, p=1.0, q=1.0`。
- Struct-LR 在 CN=0 时：预测文件中 CN 与 RA 均为 0，分数随 L3-norm 单调变化；Spearman 因浮点并列不完全等于 1，但不是另一套排序信号。
