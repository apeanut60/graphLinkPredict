# OCN 专项审计

- 验证上下文与测试 Context B 组成不同。测试正边不在验证并集中。
- 同一测试节点对在五个 setting 的 Context B 分数完全一致，最大绝对差 0。
- 两遍分块与整集 Context B 评分最大绝对差 0。固定集合改顺序、改分块大小，抽查最大绝对差 0。
- 原三种子 Context A vs B 已用冻结 checkpoint 重算：Facebook Standard AUC 差小于 0.001，但同一候选最大绝对分数差 7.08–9.49，Top-100 重合 0.12–0.22。LastFM Context B 比 Context A 低约 0.008–0.011。
- 2×2 开关与代码一致。三种子 Standard 消融已从冻结 checkpoint 重评分，并与汇总表一致。
- 早停是否因验证上下文改变而变化：未重训，不可验证。
- 官方实现未运行。实现忠实度：Adapted implementation。
