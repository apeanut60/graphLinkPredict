# GAE+Struct

- 实现：GAE Hadamard 嵌入与 `log1p([CN, RA, L3-norm])` 拼接后做逻辑回归。
- 代码：`models.py` 第 129、138、153 行。
- 忠实度：项目融合模型。
- 与第三轮 feature fusion 实验不同：后者统一逻辑回归头并在验证集上选 `C`。
