# node2vec

- 论文：Grover & Leskovec, KDD 2016, arXiv:1607.00653。
- 本次打开原文：第 3.2.2 节定义二阶转移  
  \(\alpha_{pq}(t,x)=1/p\) 若回到前一节点，\(1\) 若为前一节点的邻居，\(1/q\) 否则。目标函数为式 (1)(2) 的 Skip-gram / negative sampling。
- 代码：`analysis/lp_v2/node2vec.py` 第 35–47、59–66 行实现同一转移；游走只用 `structure_edges`。
- 边表示：Hadamard 积，逻辑回归头。
- 固定超参：walk_length=80, num_walks=10, window=10, epochs=5, negative=5, sg=1。
- 搜索网格：`(dim,p,q)` ∈ {(64,1,1),(64,0.5,1),(64,1,0.5),(64,2,0.5),(64,0.5,2),(128,1,1)}。
- 实际选中：两个数据集、五个种子全部为 `dim=128, p=1.0, q=1.0`。见 `selected_hyperparameters.csv`。
- 忠实度：Adapted implementation。官方 Snap/C++ 实现未运行。
