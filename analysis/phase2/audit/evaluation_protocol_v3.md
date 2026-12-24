# 评价协议 v3

本协议在 P0 推理审计之后确定，供第二轮主比较、消融和缺边实验使用。

## 1. 为什么不能继续把第一轮 OCN 推理当作唯一主协议

第一轮 OCN 使用 `batch_size=1024`，候选顺序为正边后接负边。审计表明：

- 重复同一推理的分数差为 0；
- 只改变候选顺序、batch size 或同 batch 的其他候选，就会改变分数、排序和 AUC；
- 这种依赖来自官方 `cn5` 按当前候选 batch 做列归一化，属于算法实现的固有性质。

因此，OCN 主结论必须绑定一个事先固定、可复现、不含测试标签的评价上下文。

## 2. 第二轮主协议

对每个数据集、每个 split seed：

1. 按第一轮相同规则构造 Standard 候选和 Degree-corrected 候选。
2. 把两种 setting 的候选节点对去重，得到无标签并集。并集只使用节点对身份，不使用标签。
3. 按 canonical pair key 排序，保证并集顺序确定。
4. 在该并集上对 OCN 做**一次完整集合评分**（`batch_size = n_union`），不再切成 1024。
5. 再按节点对提取 Standard 子集和 Degree-corrected 子集的分数。

该协议满足：

- 计算可承受：Facebook 并集约 2.65 万对，LastFM 并集约数千对，CPU 上可一次完成。
- 不使用测试标签。
- 不把测试正边加入 Structure Graph。
- 同一节点对在两种 setting 中分数相同，配对比较不再被负样本组成改变。
- 结果可复现。

它**不是**官方默认的分批推理，也**不是**第一轮 `batch=1024` 推理。报告中必须写明：这是固定无标签候选上下文下的评价。

## 3. 同时保留的对照协议

每个 Facebook 种子另外保存：

- `official_batch`：第一轮方式，batch=1024，正边后接负边；
- `setting_full`：Standard 与 Degree-corrected 各自在本 setting 的完整候选集上一次评分；
- `union`：第二轮主协议。

主表 `cross_dataset_auc_ap.csv` 中的 OCN 使用 `union`。`facebook_rescored_metrics.csv` 同时给出三种协议。

## 4. 其他方法

PA、CN、RA、L3、L3-norm、Katz、SVD-LR、node2vec、GAE 系列、Refined-GAE-adapted、Struct-LR 的分数不依赖候选 batch 组成。它们继续按节点对独立打分。

## 5. 训练与模型选择

- 消息传递、结构特征、随机游走只使用 Structure Graph。
- 监督训练正边只作为标签。
- 验证集只用于选参和早停。
- 测试集不参与选参。
- OCN 训练和验证阶段仍按训练配置中的 batch size 计算，以保持与第一轮训练过程一致。测试阶段改用本协议。
- LastFM 在本数据集验证集上独立选参，不强制使用 Facebook 最优超参数。

## 6. 缺边实验中的协议

缺边实验固定原来的监督、验证、测试正边和测试候选，只减少 Structure Graph 中的可见边。OCN 仍用同一测试候选并集做完整集合评分。Uniform 与 Node-centric 保留完全相同的可见结构边数。

## 7. 解释边界

如果后续文字写到 OCN 排名，必须同时给出评价协议。第一轮 Standard 上 OCN 第一的结论，只在第一轮固定 batch 上下文中成立；在协议 v3 下需要按第二轮重算数字重新陈述。
