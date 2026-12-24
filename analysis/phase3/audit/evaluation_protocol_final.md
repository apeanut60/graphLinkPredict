# 最终评价协议（第三轮，查看新测试指标前冻结）

本文件在候选生成和正式比较之前写入。匹配规则、验证上下文、测试上下文和主选参指标均已预先固定，不根据测试 AUC 回调。

## 1. 数据与划分

- Facebook Social Circles：4039 节点，88234 条无向边。
- LastFM Asia：7624 节点，27806 条无向边；只使用拓扑。
- 划分：`np.random.default_rng(seed)`，60% Structure Graph / 20% 监督正边 / 10% 验证正边 / 10% 测试正边。
- 原种子：42, 66, 328。
- 预先冻结的新增种子：123, 2026。

## 2. 负采样协议

### Standard
沿用既有 notebook 均匀节点编号负采样。测试 Standard 负例来自原划分中的 `test_neg`。

### Degree-corrected（DC）
保留第二轮定义：`P(v) = d_v / sum_i d_i`，结构图孤立节点概率为 0。测试 DC 随机种子为 `10000 + split_seed`。DC 与 DM 是两种不同协议。

### Degree-matched（DM，主协议为方案 A）
对每条正边 `(u,v)` 匹配一条合法非边，使其无序度数对 `(d_min, d_max)` 尽可能接近。

冻结规则：

1. 度数 0 单独成桶。若正边 `d_min = 0`，负边也必须 `d_min = 0`；若正边两端度数均大于 0，负边不得含孤立端点。
2. 先精确匹配 `(d_min, d_max)`。
3. 失败后按绝对容差 1、2、4、8 扩展。
4. 仍失败则使用 `floor(log2(d+1))` 对数桶，但仍保持零度桶隔离。
5. 每条正边、每个规则最多 4000 次尝试。
6. 禁止无自环、禁止重复无向负边、禁止与完整已知边重叠。
7. 禁止静默回退到均匀随机负采样。
8. 匹配失败的正边不进入 DM 主评价；同时在共同正边子集上重算 Standard/DC 作为公平对照。
9. 测试 DM 随机种子：`20000 + split_seed`。

方案 B（固定锚点替换）本轮不与方案 A 混合，也不作为主 DM 协议。

### Hard-CN
对每条测试正边随机选择一个锚点（种子 `30000 + split_seed`），替换另一端点。优先匹配相同 CN 和相近的另一端点度数。

冻结规则：

- 目标每条正边 10 条负例。
- CN 容差依次为 0、1、2。
- 度数容差依次为 0、1、2、4、8。
- 若正边 CN=0，负边必须 CN=0，不得强行要求 CN>0。
- 不要求全部正边都能配满 10 条负例；覆盖率必须报告。
- 全局 AUC 对负边去重；局部排序按查询保存。

### Hard-Path
同样随机锚点（种子 `40000 + split_seed`），匹配 Structure Graph 最短路径分组：

- distance=2
- distance=3
- distance>=4
- disconnected

并尽可能匹配另一端点度数。度数容差与 Hard-CN 相同。不要求全部正边匹配成功。

## 3. 验证候选

训练开始前为每个划分生成：

- Validation Standard：原划分 `val_pos` + `val_neg`
- Validation DC：种子 `11000 + split_seed`
- Validation DM：种子 `21000 + split_seed`

验证候选只用于验证。测试候选不得进入验证归一化、checkpoint 选择或超参数选择。

## 4. OCN 推理上下文

主测试上下文 **Context B**：预先冻结的 Standard、DC、DM、Hard-CN、Hard-Path 候选去重并集。并集只使用节点对身份，不使用标签。OCN 在该并集上一次完整集合评分，再按节点对提取各 setting 分数。同一节点对在同一上下文中只有一个分数。

对照上下文：

- **Context A**：第二轮协议 v3，即 Standard 与 DC 并集。
- **Context C / OCN-reference-context**：从合法无标签非边中按固定规则抽取参考集合（种子 `50000 + split_seed + 1000 * replicate`，规模 `min(20000, max(1000, |test union|))`），用该集合计算列归一化统计量后冻结，再对目标候选评分。该方案与官方 OCN 在目标候选集上自行计算列和的定义不完全等价，因此单独命名为 `OCN-reference-context`，不称为原始 OCN。

验证上下文：Validation Standard / DC / DM 的无标签并集。验证阶段对 Standard 验证候选的分数从该验证并集中提取。主选参指标冻结为 **Validation Standard ROC-AUC**。

工程分块：若先在完整冻结上下文上累积列归一化统计量，并同时冻结正交化所用的 CN1 最大绝对值尺度，再分块评分，则属于与完整集合评分等价的两遍计算。这与算法 mini-batch 重新归一化不同。只冻结列和、不冻结正交化尺度，不能保证与完整集合评分等价。

## 5. 训练与模型选择

- 消息传递、结构特征、随机游走只使用 Structure Graph。
- 主比较中，非 OCN 方法优先加载已有 checkpoint，不因新测试协议重新训练。
- OCN 因验证协议从 `batch=1024` 改为冻结验证上下文，需要按新验证规则重新选择 checkpoint。
- 主模型选择指标：Validation Standard ROC-AUC。
- 不得用测试集选择上下文、checkpoint 或匹配规则。

## 6. 指标

- 全局：ROC-AUC、AP。
- 组内：CN 分组、CN×Community；每组至少 10 个正例和 10 个负例，否则记 NA。
- 局部困难排序：Pairwise accuracy、MRR、Hits@1/3/10。同分使用平均排名。
- 随机种子报告均值、样本标准差、配对差值和胜出次数。五个划分不是五个独立网络。

## 7. 允许比较的范围

主结果表只收录最终协议下的结果。第一轮 batch=1024、第二轮协议 v3、以及 `OCN-reference-context` 只能作为历史或敏感性对照，不得与最终主表混用。
