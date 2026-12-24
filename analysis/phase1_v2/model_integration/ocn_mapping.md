# OCN 结构映射

本文在实现前对照原论文、官方仓库与本项目适配实现。主实验选择 **OCN**，不使用 OCNP，也不使用 L3 / L3-norm 代替。

完整对照同时保存在 `analysis/model_integration/ocn_mapping.md`。

## 1. 来源

| 项目 | 取值 |
|---|---|
| 论文 | Mo et al., *OCN: Effectively Utilizing Higher-Order Common Neighbors for Better Link Prediction*, arXiv:2505.19719 |
| 官方仓库 | https://github.com/qingpingmo/OCN |
| Commit | `530c142779f3039fd978e97a2e775426d9d3d49f`（2025-10-16） |
| 官方环境 | `environment.yml`：Python 3.10.13，torch 2.5.1，torch-geometric 2.6.1，torch-sparse 0.6.18，CUDA 12.4 |
| 官方训练入口 | `NeighborOverlap_large.py` |
| 官方主模型 | `--predictor cn5` → `model.CNLinkPredictorOringin` |
| OCNP 入口 | `--predictor cn7` → `model.CNLinkPredictorbaselearn`（多项式滤波近似正交化） |

论文第 4.2 节与第 6 节写明：OCN 用 Algorithm 1 的 Gram-Schmidt / 运行内积做跨阶正交化；OCNP 用正交多项式滤波近似 `OCN^k ≈ Σ α_k CN^k`。官方 README 中全部 OCN 命令使用 `predictor cn5`，全部 OCNP 命令使用 `predictor cn7`。本轮主模型采用 `cn5`。

当前 `linkPred` 环境没有 CUDA、PyG、`torch_sparse` 或 `pygho`，无法直接运行官方脚本。本项目实现记为 **OCN-adapted**：保留 `cn5` 的核心计算，用 PyTorch / SciPy 重写稀疏运算。

## 2. 论文公式与官方模块

### 2.1 多阶共同邻居

论文定义：

\[
CN^{k}(u,v)=\sum_{\substack{2(k-1)<k_1+k_2\le 2k\\ k_1\le k,\,k_2\le k}}
\bigl(A^{k_1}\bigr)_u\odot\bigl(A^{k_2}\bigr)_v
\]

官方训练代码实际构造为：

- `cn1 = adjoverlap(adj, adj, edge)`
- `adj2 = adj @ adj`
- `cn2 = adjoverlap(adj, adj2, edge)`

本项目按同一接口实现。这与官方 `cn5` 训练入口一致，但并不展开论文中 `CN^2` 的全部 `(k1,k2)` 组合。该差异来自官方代码本身。

### 2.2 归一化与正交化

官方 `CNLinkPredictorOringin`：

1. 对 `cn1` 按列和归一化；
2. 训练时用运行内积把 `cn2` 对归一化 `cn1` 做 Gram-Schmidt 型去相关；
3. 再对正交化后的 `cn2` 按列和归一化；
4. `xcn1 = cn1 @ x`，`xcn2 = cn2 @ x`；
5. 与 `x[i] * x[j]` 一起送入 MLP。

### 2.3 本项目保留的核心

- 节点 embedding / MPNN 表示；
- 一阶与二阶共同邻居结构；
- 跨阶运行内积正交化；
- 列归一化；
- Hadamard 节点对表示 + MLP；
- BCE / logsigmoid 训练损失；
- checkpoint 保存运行内积，保证 Standard 与 Degree-corrected 共用同一推理状态。

测试图只使用 Structure Graph。验证集 ROC-AUC 用于早停和少量隐藏维度选择。
