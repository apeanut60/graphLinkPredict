# Stage 1 核验后的 Findings

本文只写独立重算后仍能站住的陈述。数字来自 `analysis/final_audit/`，不是从 `findings_final.md` 抄写。三种子与五种子分开。五个划分来自同一网络，不宣称统计显著。

最终状态：**CONDITIONAL PASS**。主预测可完整重算；官方实现、部分辅助实验和 Hard-CN 匹配质量仍构成条件。

## 1. 协议与数据

- Facebook 4039 节点 / 88234 边；LastFM Asia 7624 节点 / 27806 边，只用拓扑。
- 划分由 `np.random.default_rng(seed)` 按 60/20/10/10 切开。五个种子 42/66/328/123/2026 的划分互斥，验证/测试边不进入 Structure Graph。
- 主评价协议：Standard、DC、DM、Hard-CN、Hard-Path。OCN 主分数来自冻结 Context B。
- DC 不是严格度匹配。DM 方案 A 覆盖率 1.000。

## 2. 五种子主结果

独立重算的 50 个第三轮预测文件与第三轮汇总表逐项一致，AUC/AP 绝对差为 0。Findings 中抽查的 34 个四位小数声明全部在正常四舍五入后成立。

Standard / DC / DM 五种子平均 AUC：

Facebook：Struct-LR 0.9922 / 0.9766 / 0.9641；GAE+Struct 0.9912 / 0.9783 / 0.9668；OCN 0.9900 / 0.9829 / 0.9742；node2vec 0.9834 / 0.9755 / 0.9668。

LastFM：node2vec 0.9042 / 0.9047 / 0.9032；Katz 0.8850 / 0.8251 / 0.8335；OCN 0.8600 / 0.8255 / 0.8298；Struct-LR 0.8591 / 0.8260 / 0.8307；Refined-GAE-adapted 0.8153 / 0.4700 / 0.4973；GAE-dot 0.7607 / 0.5016 / 0.5260。

PA：Facebook Standard / DC / DM = 0.8305 / 0.5378 / 0.5000；LastFM = 0.7905 / 0.4407 / 0.5000。

LastFM 五个划分上，node2vec Standard AUC 都高于 Struct-LR，配对差均值 0.0451。

## 3. 困难负样本

Facebook Hard-CN 五种子平均 AUC：RA 0.7652，GAE+Struct 0.7434，Struct-LR 0.7399，OCN 0.7358，CN 0.6986，node2vec 0.6222。

LastFM Hard-CN：node2vec 0.6991，L3-norm 0.6654，OCN 0.6645，Struct-LR 0.6633。

匹配正边子集对照表明：把 Standard 限制到 Hard-CN 成功匹配的正边后，Facebook Struct-LR 仍约 0.9907；同一正边集合上的 Hard-CN 约 0.6867。Hard-CN 下降不是只因为丢掉未匹配正边。

Facebook Hard-CN 覆盖并不完整，且正负 CN 仍有差距，因此正式名称使用 `CN-aware hard negative sampling`。

局部排序按 query 重算。Facebook Hard-CN pairwise accuracy：Struct-LR 0.7066，RA 0.6678，OCN 0.6469，node2vec 0.5833。

## 4. 结构分解与 CN 组

Standard 上，CN 的跨组比较权重：Facebook 0.9599，LastFM 0.5434。Facebook Standard 上 CN 的 within excess 0.0051，between excess 0.4768。Hard-CN 把 Facebook 同组权重提高到 0.6585。分解重构误差最大约 3e-16。跨组权重不是跨组边数比例。

LastFM Standard CN=0：node2vec 0.8166，Refined-GAE-adapted 0.7170，OCN 0.7105，Struct-LR 0.6971，CN 0.5000。CN≥3 负例不足，记 NA。

## 5. OCN

OCN 分数依赖候选上下文。原三种子 Context A 与 B 的 Standard AUC 可以很接近，但 Facebook Top-100 重合只有 0.12–0.22，同一候选最大绝对分数差 7.08–9.49。两遍分块与整集评分一致。

三种子 Standard 消融：LastFM Full 0.8593，低于 Base 0.8788 和 Orth 0.8794。Full OCN 没有稳定超过更简单变体。三种子结果不与五种子主表混排。

## 6. Refined-GAE-adapted

LastFM 上该模型 DC/DM AUC 接近随机。DC 负例上，其分数与度数乘积的 Spearman 五种子均值 0.9619。DM 已匹配孤立端点后仍崩溃，因此孤立点支持集不一致不是充分解释。

训练负采样控制只有三种子汇总表，没有逐候选预测，保持部分可验证。GAE-dot 在 DM 训练后恢复，不能直接证明 Refined-GAE-adapted 的机制。

## 7. 融合与缺边

三种子融合：Facebook Standard 上 node2vec 相对结构特征增量约 +0.0026；LastFM 约 +0.0574。无逐候选预测，列为 Conditional / Supplementary。

缺边实验协议标记为 phase-2 v3 auxiliary，不与最终 Context B 主结果相减。

## 8. 主结论分级

1. DM 比 DC 更严格，且 PA 在 DM 上失去度数乘积判别力：**Supported**
2. LastFM node2vec 优势不依赖 Standard 负采样，且 CN=0 组内仍突出：**Supported**
3. Facebook Standard 高 AUC 主要来自不同 CN 组之间的排序：**Supported**
4. OCN 分数和 Top-K 依赖候选上下文：**Supported**
5. Full OCN 没有稳定超过更简单消融变体：**Supported**（三种子、固定 hiddim）
6. Hard-CN 显著降低 Standard 高分，且不只是正例子集效应：**Supported**，但名称和覆盖率受限
7. LastFM Refined-GAE-adapted 的 DC/DM 崩溃不能只用孤立点解释：**Supported** 作为现象；剩余机制 **Unresolved**

## 9. 不进入主结论的内容

- 第二轮协议 v3 的 LastFM OCN Standard 0.8691
- 缺边实验的跨协议差值
- 把三种子消融/融合写成五种子主结果
- 把适配实现写成官方复现
