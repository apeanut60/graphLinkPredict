# OCN 结构映射

本文在实现前对照原论文、官方仓库与本项目适配实现。主实验选择 **OCN**，不使用 OCNP，也不使用 L3 / L3-norm 代替。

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

论文第 4.2 节与第 6 节写明：OCN 用 Algorithm 1 的 Gram-Schmidt / 运行内积做跨阶正交化；OCNP 用正交多项式滤波近似 `OCN^k ≈ Σ α_k CN^k`。官方 README 中 Cora/Citeseer/Pubmed/collab/ppa/citation2/ddi 的 OCN 命令全部使用 `predictor cn5`，OCNP 命令全部使用 `predictor cn7`。本轮主模型采用 `cn5`。

当前 `linkPred` 环境没有 CUDA、PyG、`torch_sparse` 或 `pygho`，无法直接运行官方脚本。本项目实现记为 **OCN-adapted**：保留 `cn5` 的核心计算，用 PyTorch / SciPy 重写稀疏运算。

## 2. 论文公式与官方模块

### 2.1 多阶共同邻居

论文式 (1) 附近：

\[
CN^{k}(u,v)=\sum_{\substack{2(k-1)<k_1+k_2\le 2k\\ k_1\le k,\,k_2\le k}}
\bigl(A^{k_1}\bigr)_u\odot\bigl(A^{k_2}\bigr)_v
\]

官方训练代码实际构造为：

- `cn1 = adjoverlap(adj, adj, edge)`：两端一阶邻居指示向量的重叠，对应一阶共同邻居。
- `adj2 = adj @ adj`
- `cn2 = adjoverlap(adj, adj2, edge)`：源点一阶邻居与终点二阶 walk 计数的重叠。

`utils.spmoverlap_` 在重叠位置保留其中一个稀疏矩阵的取值。本项目按同一接口实现：`cn1` 取二值重叠，`cn2` 取 `A^2` 终点行上的 walk 计数。这与官方 `cn5` 训练入口一致，但并不展开论文中 `CN^2` 的全部 `(k1,k2)` 组合。该差异来自官方代码本身，不是本轮另加的近似。

### 2.2 路径 / 列归一化

论文第 5 节：节点系数除以该节点作为共同邻居参与的 walk / 路径规模，减轻高阶 CN 过平滑。

官方 `CNLinkPredictorOringin.multidomainforward`：

1. `col_sum = cn1.sum(dim=0)`，空列保持 0；
2. `normalized_cn1 = cn1 * (1 / col_sum)`；
3. 正交化之后，对 `cn2` 再按列和做一次同样的归一化。

当阶数为 1 时，该归一化与 RA 的度归一化同方向，但 OCN 后续还有正交化、MPNN 聚合和 MLP，不能把归一化后的 CN 分数直接当成 OCN。

### 2.3 跨阶正交化

论文 Algorithm 1 与第 4.1 节：用 Gram-Schmidt 去掉不同阶 CN 系数向量的线性相关；mini-batch 上维护运行内积

\[
\hat\xi_t \leftarrow (1-\beta_t)\hat\xi_{t-1}+\beta_t\xi_t,\qquad \beta_t=1/t.
\]

官方 `innerprod1`：仅在 `training=True` 时用稀疏 Hadamard 积之和更新 `innerprod`；推理阶段复用训练结束时的运行内积。随后

\[
CN^{2} \leftarrow CN^{2} - \frac{\hat\xi}{\max |normalized\_cn1|}\, normalized\_cn1.
\]

本项目按同一更新规则实现，不改成逐边精确 Gram-Schmidt，也不改成 OCNP 多项式滤波。

### 2.4 节点编码与预测头

论文式 (4)：

\[
\mathrm{OCN}(i,j,A,X)=\mathrm{MPNN}(i,A,X)\odot\mathrm{MPNN}(j,A,X)+\sum_{k=1}^{K}\alpha_k\,\mathrm{OCN}^{k}\cdot\mathrm{MPNN}(A,X).
\]

官方 `cn5` 前向：

1. GNN 得到节点表示 `x`；
2. `xcn1 = normalized_cn1 @ x`，`xcn2 = normalized_cn2 @ x`（`spmm_add`）；
3. `xij = xijlin(x[i] * x[j])`；
4. `alpha = sigmoid(alpha_param).cumprod()`；
5. `score = lin(alpha[0] * xcn1lin(xcn1) + alpha[1] * xcn2lin(xcn2) + beta * xij)`。

`cn5` 定义了 `xlin` / `xcnlin` / `xcn4lin`，但 `multidomainforward` 并不使用它们。本项目按实际前向实现，不额外拼接这些未使用支路。

官方损失：`-logsigmoid(pos) - logsigmoid(-neg)`，等价于对 logit 做 BCE。

官方 `maskinput`：每个 batch 从消息传递图中去掉当前训练正边。OGB 协议里训练正边属于输入图，因此必须遮蔽。本项目统一协议中，监督训练正边本来就不在 60% Structure Graph 中，训练目标边不会通过“看见自己”泄漏。

## 3. 本项目实现对照

| 论文 / 官方要素 | 官方实现 | 本项目 |
|---|---|---|
| 模型选择 | OCN=`cn5`，OCNP=`cn7` | 只实现 OCN / `cn5` 计算结构 |
| 节点输入 | 有特征用原始 `x`；无特征数据集走 embedding | Facebook 无属性，使用可训练节点 embedding |
| MPNN | `GCN` + `puregcn` / `gcn` / `gin` 等 | 1 层 pure GCN 风格传播，LayerNorm 可选 |
| CN1 / CN2 | `adjoverlap` + `adj @ adj` | SciPy 稀疏行重叠，定义与官方入口一致 |
| 归一化 | 按 batch 列和缩放 | 同样按当前候选 batch 列和缩放 |
| 正交化 | 运行内积 Gram-Schmidt | 同样维护 `innerprod` 与 `n` |
| 预测器 | `xcn1lin` / `xcn2lin` / `xijlin` / `lin` | 同结构 MLP |
| 边遮蔽 | `maskinput` 去掉当前训练正边 | Structure Graph 本不含监督/验证/测试正边 |
| 稀疏后端 | `torch_sparse` + `pygho` | PyTorch sparse + SciPy |
| 模型选择 | 验证 Hits@K | 本项目验证集 ROC-AUC 早停 |
| 负样本 | 训练时 `negative_sampling` | 本项目监督训练负边，1:1 |

## 4. 明确不做的替换

- 不用 L3 或 L3-norm 命名为 OCN。
- 不用 OCNP / `cn7` 代替主实验 OCN。
- 不做 Orth-only、Normalized-only 消融。
- 不把本实现的 Facebook 分数写成原论文 OGB SOTA 复现。

## 5. 计算与协议限制

- Facebook 4039 节点上，`A^2` 约 1.44×10^6 个非零元，可在 CPU 上按 batch 计算 CN2。
- 列归一化依赖当前 batch 的候选集合。官方训练与测试同样按 batch 计算；本项目 Standard 与 Degree-corrected 推理使用相同 batch 大小和同一 checkpoint，但不同 setting 的负样本组成不同，因此 batch 列统计可以不同。这是官方实现的固有性质，不是两套模型。
- 官方 collab 命令含 `--use_valedges_as_input`。本项目禁止验证/测试正边进入消息传递图，测试阶段仍只使用 Structure Graph。
