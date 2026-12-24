# OCN 2×2 组件消融

主消融固定隐藏维度为该种子 Full OCN 在最终验证协议下选出的维度，四个变体独立早停。`OCN-Base` 是本项目额外构造的控制变体，不是原论文模型。

关闭 normalizedCN 不等于删除全部归一化。OCN-Orth 保留正交化，但不再做列和归一化。OCN-Base 使用原始 CN1/CN2 权重。

## 主结果

三种子平均 AUC 见 `ocn_factorial_ablation.csv`。组件效应见 `ocn_component_effects.csv`。

Facebook Standard：Base 0.9899，Orth 0.9901，normalizedCN 0.9893，Full 0.9899。四个变体几乎重合。

LastFM Standard：Base 0.8788，Orth 0.8794，normalizedCN 0.8657，Full 0.8593。Full 低于另外三个变体。交互对比为负。

Facebook Hard-CN：normalizedCN 0.7424，Full 0.7341，Base 0.6557，Orth 0.6548。在这一困难设置下，normalizedCN 的收益更明显，正交化没有稳定增益。

LastFM Hard-Path：normalizedCN 0.6339，Full 0.6305，Base 0.5655，Orth 0.5647。

## 解释边界

- 这些差值是指定指标上的配对实验差，不是普遍数学协同的证明。
- 本轮没有做四个变体各自的大规模独立超参数搜索，只做了固定架构主消融。
- Full OCN 没有在两个数据集上稳定占优。这一点与第二轮方向一致，并且在补上 Base 之后仍然成立。
- 第二轮消融使用协议 v3 和 batch=1024 验证，不能与本表直接混排。
