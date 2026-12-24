# OCN 2×2 ablation

- 开关代码：`analysis/lp_v2/ocn.py` `OCNPredictor.orthogonalize`。
  - `full`：normalize → orthogonalize → normalize
  - `orth`：只正交化
  - `normalized`：只做 normalizedCN
  - `base`：原始 CN1/CN2，项目控制，不是论文模型
- 论文对应：第 7.2 节 OCN-Orth 去掉 normalizedCN 影响；OCN-normalizedCN 保留归一化并去掉正交化。
- 主消融固定 hiddim 为该种子 Full OCN 最终验证选出的维度，四个变体独立早停。三种子。
- 本次用冻结 factorial checkpoint 在 Context B 上重评 Standard AUC，与 `ocn_factorial_ablation.csv` 一致。
- 组件效应用原始精度重算，见 `analysis/final_audit/ocn_audit/component_effects_recomputed.csv`。
- LastFM Standard 三种子：Base 0.8788，Orth 0.8794，normalizedCN 0.8657，Full 0.8593。
