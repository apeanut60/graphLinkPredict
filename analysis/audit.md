# 仓库审计（第一阶段）

审计日期：2026-12-23。结论以仓库现有文件为准，不假设存在 README、checkpoint 或任务说明中点名但未实现的模型。

## 1. 目录、文档与环境

仓库当前是单 notebook 项目，没有 `README`、`requirements.txt` 或 Python 包结构。

| 路径 | 作用 |
|---|---|
| `link_prediction.ipynb` | 唯一训练与评价实现 |
| `link_prediction.html` | notebook 导出页 |
| `data/facebook_combined.txt.gz` | SNAP Facebook Social Circles，4039 节点、88234 条无向边 |
| `results/facebook/` | 已保存的指标、逐边分数和图 |
| `results/facebook.zip` | 上述结果的打包副本 |

可复现实验环境是 conda 环境 `linkPred`（Python 3.11.18，NumPy / SciPy / pandas / scikit-learn / NetworkX 3.6.1 / PyTorch 2.15.0 / Matplotlib）。系统默认 `python3` 缺少这些依赖。

## 2. 实际实现的方法与数据

任务说明中的方法名单与仓库实现不一致。仓库实际比较的是：

- 启发式：PA、CN、RA、L3、L3-norm、Katz
- 浅层嵌入：SVD-LR
- 图自编码器：GAE-dot、GAE-LR、GAE+Struct
- 结构对照：Struct-LR

notebook 明确写明：L3-norm **不是** OCN；当前 GAE **不是** Refined-GAE；仓库 **没有** node2vec。本阶段按实际实现分析，不补训缺失模型。

数据预处理：读取边表，节点重编号，无向边规范为 `source < target`，去自环并去重。原始文件本身已无自环、无反向重复边。SHA256：`125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7`。

## 3. 划分方式

每个 seed 将唯一无向边随机排列后切成：

- 60% 结构图 / 训练图（特征、SVD、GAE 消息传递只使用该图）
- 20% 监督训练正边
- 10% 验证正边
- 10% 测试正边

负边从**完整已知边集**的补集中均匀抽取节点对，训练/验证/测试负边互不重复，正负比例 1:1。已保存划分种子为 42、66、328。

原 notebook 另做了“同锚点度匹配”诊断。该协议与本阶段要求的 degree-corrected 负采样不同，不能直接当作 Setting B。

## 4. 保存内容

| 项目 | 状态 |
|---|---|
| 配置 `results/facebook/config.json` | 有 |
| 运行元数据、GAE 最佳 epoch / 验证 AUC | 有 |
| 随机种子 | 有：42、66、328 |
| 训练图边表、完整划分文件 | 无独立文件，但可由数据 + seed 精确重建 |
| 模型 checkpoint / 嵌入 | **无** |
| 每条测试边分数 | **有**：`scores_seed_{seed}.csv.gz` |
| 标准化评价脚本 | 评价逻辑在 notebook 内，无独立脚本 |

历史 Standard 分数覆盖 PA/CN/RA/L3/L3-norm/Katz/SVD-LR/GAE-dot/GAE-LR/GAE+Struct/Struct-LR。每个 seed 的 `random` 设置含 8824 正边 + 8824 负边。

## 5. 泄漏检查

对三个 seed 重建划分并与历史分数对齐后：

- 无向边已规范为同一节点对，保存分数中全部满足 `u < v`。
- 验证正边、测试正边、监督训练正边均不在 60% 结构图中。
- SVD 与 GAE 只在结构图上拟合；GAE 验证集只用于早停。
- 历史测试负边均不在完整已知正边集中，正负样本无重叠。
- 保存的 `CN_count`、PA、训练图度数与仅用结构图重算的结果一致。
- 启发式分数可由结构图精确重算。

未发现验证/测试正边进入训练图，也未发现原评价负样本误包含真实已知边。

仍需记录的协议限制：

- 结构图只保留 60% 边，属于静态缺边评价，不是时间外推。
- 原负采样按节点编号均匀抽取，端点度数分布与正边不同。
- 无 checkpoint。要对**新的** degree-corrected 候选打分，启发式可直接重算；SVD-LR 与 GAE 系列必须在相同划分和超参下重拟合后推理。这不是新模型，也不改原算法。

## 6. 哪些实验可以直接运行

**可直接基于已保存 Standard 分数运行：**

- Setting A 的 AUC / AP
- Exp 2.1 CN 分组（需按本阶段阈值重分组）
- Exp 2.2 社区分组（需在重建训练图上跑 Louvain）
- Exp 2.3 Top-K 重合度与独有正确预测

**需要补充推理后才能运行：**

- Exp 1 Setting B：测试正边保持不变，负边改为训练图度数加权采样。历史分数不能复用到新负边上。
- PA 诊断可在新负边上直接计算。
- 学习模型必须先重拟合。审计中对 seed 42 做了同配置重拟合：启发式分数完全一致；GAE-dot / SVD-LR 分数最大绝对差约 `1e-5`；GAE-LR 的 AUC 与历史值相差小于 `1e-4`。Setting A 仍报告历史分数；Setting B 使用重拟合模型对新候选推理。

**本阶段不做：** OCN 消融、非均匀缺边、新模型训练。
