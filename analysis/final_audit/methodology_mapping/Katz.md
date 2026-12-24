# Katz

- 实现定义：截断 Katz，只保留 2、3、4 阶项。
- 公式代码：`features.py` 第 53–58 行  
  `beta**2 * cn + beta**3 * l3 + beta**4 * rowdot(A2, A2)`。
- `beta = 0.8 / max(1, max_degree)`，第 35 行。
- 不含 1 阶项，也不做无穷级数闭合。
- 忠实度：截断实现，不是完整 Katz 指数。
- 来源：Katz 1953 的截断近似；原始公式编号 Unverified。
