# CN

- 公式：\(s(u,v)=|N(u)\cap N(v)|=(A^2)_{uv}\)。
- 代码：`analysis/lp_analysis/features.py` 第 44、48 行，`rowdot(self.A, self.A, edges)`。
- 配置：无学习超参。邻接矩阵来自 Structure Graph。
- 忠实度：精确共同邻居计数。
- 来源：经典 Common Neighbors；原始论文公式编号 Unverified。
