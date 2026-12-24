# RA

- 公式：\(s(u,v)=\sum_{z\in N(u)\cap N(v)} 1/d_z\)。
- 代码：`features.py` 第 30–32 行构造 `R = A D^{-1}`，零度逆度数保持 0；第 49 行 `rowdot(self.R, self.A, edges)`。
- 孤立点：逆度数为 0，不会出现除零。
- 忠实度：Structure Graph 上的精确实现。
- 来源：Zhou, Lü, Zhang, Resource Allocation, 2009。本次未重新打开原文 PDF，公式编号 Unverified。
