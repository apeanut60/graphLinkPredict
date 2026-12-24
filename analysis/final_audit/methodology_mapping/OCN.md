# OCN

- 论文：Juntong Wang, Xiyuan Wang, Muhan Zhang, NeurIPS 2025, arXiv:2505.19719。本次打开 HTML 原文。
- 论文式 (1)：k 阶共同邻居集合定义。第 4.1 节给出基于 walk 计数的 \(CN^k(u,v)\) 向量与 Gram-Schmidt / 运行内积正交化。第 5 节给出按 walk 参与次数做的 normalizedCN。第 6 节式 (3)(4) 给出 \(OCN^0=h_i\odot h_j\) 与多阶聚合。
- 官方仓库：https://github.com/qingpingmo/OCN 。本次核对 commit `530c142779f3039fd978e97a2e775426d9d3d49f` 存在，日期 2025-10-16。主模型入口为 `--predictor cn5`。
- 代码：`analysis/lp_v2/ocn.py`。`cn1` 为一阶重叠，`cn2 = overlap(A, A^2)`，与官方 cn5 训练入口一致，并不展开论文 \(CN^2\) 的全部 \((k_1,k_2)\) 组合。该差异来自官方代码路径。
- 列归一化：`column_normalize`，cn1 复现官方 empty-column / unit-column 处理。
- 正交化：运行内积 `innerprod`，系数 `inner / max|cn1|`。
- 推理：最终协议在冻结 Context B 上计算列和；验证上下文是 Validation Standard/DC/DM 并集，二者组成不同。
- 历史映射草稿 `analysis/model_integration/ocn_mapping.md` 把作者写成 “Mo et al.”，与论文作者不符。这是文档错误，不改变代码路径。
- 忠实度：Adapted implementation。本机缺少 CUDA / PyG / torch_sparse，官方脚本未运行。
- `OCN-Base` 是本项目控制变体，不是论文模型。
