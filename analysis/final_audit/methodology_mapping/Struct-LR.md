# Struct-LR

- 实现：`log1p([CN, RA, L3-norm])` 后接 StandardScaler + LogisticRegression。
- 代码：`models.py` 第 127–128、139、146–154 行。
- 训练对：Standard 训练正负例。
- CN=0 核对：第三轮 Standard 预测中，CN=0 时候选的 CN 与 RA 均为 0，Struct-LR 随 L3-norm 单调变化。Spearman 因浮点并列可低于 1，AUC 与 L3-norm 在多数种子上一致。
- 忠实度：项目结构控制模型。
