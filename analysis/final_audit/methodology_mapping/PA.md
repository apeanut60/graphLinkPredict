# PA

- 公式：\(s(u,v)=d_u d_v\)，度数来自 Structure Graph。
- 代码：`analysis/lp_analysis/features.py` 第 47 行，`self.d[u] * self.d[v]`。
- 配置：无学习超参。
- 忠实度：Structure Graph 上的精确启发式。
- 来源：经典 preferential attachment 启发式；本次未重新打开原始论文页，公式按代码与通行定义核对。原始论文公式编号 Unverified。
- 审计要点：DM 上五种子 PA AUC 分别为 Facebook 0.5000016、LastFM 0.5000000，与度数乘积匹配一致，不是指标错位。
