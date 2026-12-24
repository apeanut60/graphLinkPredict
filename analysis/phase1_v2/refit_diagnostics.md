# 历史重拟合差异诊断

本轮主结果全部来自新的同一 checkpoint 配对分数。历史 Standard 分数只用于复核，不进入新的配对比较。

## 1. 旧问题

- 原 notebook 没有保存 checkpoint。
- 第一阶段 Standard 读取历史 notebook 分数，Degree-corrected 使用同配置重拟合模型。
- 第一阶段 `load_checkpoint` 丢弃了 GAE `state_dict`，只保留 eval 前向后的嵌入。
- 学习模型分数是 logit / `decision_function`，不是概率。

## 2. 本轮复核：v2 Standard 分数 vs 历史 Standard 分数

| seed | model | max abs score diff | corr | historical AUC | v2 AUC |
|---|---|---:|---:|---:|---:|
| 42 | SVD-LR | 3.62549e-06 | 1.000000 | 0.9794 | 0.9794 |
| 42 | GAE-dot | 4.31957e-06 | 1.000000 | 0.9611 | 0.9611 |
| 42 | GAE-LR | 0.573466 | 0.999952 | 0.9653 | 0.9652 |
| 42 | GAE+Struct | 0.00753797 | 1.000000 | 0.9901 | 0.9901 |
| 42 | Struct-LR | 0 | 1.000000 | 0.9913 | 0.9913 |
| 42 | PA | 0 | 1.000000 | 0.8313 | 0.8313 |
| 42 | CN | 0 | 1.000000 | 0.9812 | 0.9812 |
| 42 | RA | 0 | 1.000000 | 0.9832 | 0.9832 |
| 42 | L3 | 0 | 1.000000 | 0.9816 | 0.9816 |
| 42 | L3-norm | 0 | 1.000000 | 0.9889 | 0.9889 |
| 42 | Katz | 0 | 1.000000 | 0.9885 | 0.9885 |
| 66 | SVD-LR | 1.90308e-06 | 1.000000 | 0.9806 | 0.9806 |
| 66 | GAE-dot | 7.46143e-06 | 1.000000 | 0.9495 | 0.9495 |
| 66 | GAE-LR | 0.305212 | 0.999951 | 0.9567 | 0.9566 |
| 66 | GAE+Struct | 0.50119 | 0.999968 | 0.9913 | 0.9914 |
| 66 | Struct-LR | 0 | 1.000000 | 0.9917 | 0.9917 |
| 66 | PA | 0 | 1.000000 | 0.8340 | 0.8340 |
| 66 | CN | 0 | 1.000000 | 0.9822 | 0.9822 |
| 66 | RA | 0 | 1.000000 | 0.9846 | 0.9846 |
| 66 | L3 | 0 | 1.000000 | 0.9821 | 0.9821 |
| 66 | L3-norm | 0 | 1.000000 | 0.9893 | 0.9893 |
| 66 | Katz | 0 | 1.000000 | 0.9888 | 0.9888 |
| 328 | SVD-LR | 1.90308e-06 | 1.000000 | 0.9815 | 0.9815 |
| 328 | GAE-dot | 0.0050418 | 1.000000 | 0.9508 | 0.9508 |
| 328 | GAE-LR | 1.04068 | 0.999972 | 0.9558 | 0.9559 |
| 328 | GAE+Struct | 0.78886 | 0.999969 | 0.9913 | 0.9912 |
| 328 | Struct-LR | 0 | 1.000000 | 0.9926 | 0.9926 |
| 328 | PA | 0 | 1.000000 | 0.8289 | 0.8289 |
| 328 | CN | 0 | 1.000000 | 0.9810 | 0.9810 |
| 328 | RA | 0 | 1.000000 | 0.9836 | 0.9836 |
| 328 | L3 | 0 | 1.000000 | 0.9819 | 0.9819 |
| 328 | L3-norm | 0 | 1.000000 | 0.9901 | 0.9901 |
| 328 | Katz | 0 | 1.000000 | 0.9895 | 0.9895 |

## 3. 检查项与原因

- 模型参数与最佳 epoch：本轮 GAE 最佳 epoch 仍为 59 / 34 / 72，与历史 `run_metadata.csv` 一致。
- 随机数：GAE 使用 `torch.manual_seed(split_seed)`；SVD 使用 `random_state=split_seed`；LR 使用 `random_state=0`。
- 正负训练样本顺序：与原 notebook 相同，先正边后负边。
- 特征：Struct-LR / GAE+Struct 使用 `log1p(CN, RA, L3-norm)`，再经 StandardScaler。
- Logistic Regression：`C=1, max_iter=300, random_state=0`。
- 推理：GAE `eval()`，dropout 关闭。保存的是最佳验证 AUC 对应的 eval 嵌入。
- checkpoint：本轮保存完整 `state_dict`、嵌入和分类头；重新加载后 Standard 分数最大绝对差为 0。
- 分数类型：GAE-dot 为内积 logit；其余学习头为 `decision_function`。

启发式与 Struct-LR 与历史分数逐位一致。SVD-LR 与 GAE-dot 的 AUC 几乎不变。GAE-LR 与 GAE+Struct 仍可能出现较大逐边 logit 差，但排序相关接近 1，AUC 变化很小。无法逐位复现的原因是原 notebook 未保存训练状态，且 GAE 训练含 dropout 与稀疏乘法，重训轨迹不能保证 bit-identical。该差异不影响本轮配对比较，因为 Standard 与 Degree-corrected 都使用本轮同一 checkpoint。

## 4. 配对检查

- 配对记录数：24
- 同一 checkpoint：True
- 重新加载后 Standard 分数最大绝对差：0

## 5. 度匹配残余

         setting    label  mean_degree  median_degree  std_degree
        standard positive    64.074456           50.0   72.083395
        standard negative    25.724898           15.0   30.463719
degree_corrected positive    64.074456           50.0   72.083395
degree_corrected negative    60.227731           47.0   63.593888

Degree-corrected 负样本端点平均度数为 60.23，正样本为 64.07，中位数分别为 47 和 50。拒绝已存在边之后，负样本度数仍略低于正样本。
