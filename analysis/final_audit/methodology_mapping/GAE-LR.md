# GAE-LR

- 实现：与 GAE-dot 共用同一 GAE 嵌入，边特征为 Hadamard 积，再接 StandardScaler + LogisticRegression。
- 代码：`models.py` 第 24–32、137、152 行。
- 忠实度：项目预测头，不是 Kipf & Welling 原文解码器。
