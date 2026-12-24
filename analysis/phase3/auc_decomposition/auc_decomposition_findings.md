# 总体 AUC 的 CN 分组分解

分解定义：

\[
A_{ij}=P(s_i^+>s_j^-)+\frac12 P(s_i^+=s_j^-),\qquad
w_{ij}=\frac{n_i^+}{N^+}\frac{n_j^-}{N^-},\qquad
AUC=\sum_{i,j}w_{ij}A_{ij}.
\]

五个种子上，权重和为 1，重建误差最大约 `3.3e-16`。这是描述性分解，不是因果分析。热图对平均正例或负例少于 10 的格子记为 NA。

## 主要观察

Facebook Standard 上，同 CN 组比较权重只有约 0.040，跨组权重约 0.960。CN 的 within excess 约 0.005，between excess 约 0.477。OCN、Struct-LR、node2vec 的超额 AUC 也主要来自跨组比较。

LastFM Standard 上，同组权重升到约 0.457。node2vec 的 within excess 约 0.144，明显高于 CN/RA 接近 0 的组内贡献。

DM 把 Facebook 同组权重从约 0.040 提高到约 0.091，但跨组比较仍然占多数。Hard-CN 把 Facebook 同组权重提高到约 0.659。

LastFM DM 上，Refined-GAE-adapted 的 within excess 为负，约 -0.061，说明它在同 CN 组内部的排序低于随机。

## 解释边界

高总体 AUC 可以主要由组间分离贡献。组内 AUC 更低，并不自动否定模型在跨组任务上的有效性；反过来，总体高分也不能说明模型擅长同结构组内部的细粒度排序。LastFM Standard 负例中 CN≥3 很少，相关组间格子不稳定，报告时记 NA。
