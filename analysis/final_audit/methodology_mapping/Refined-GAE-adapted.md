# Refined-GAE-adapted

- 论文：Ma, Wang, Wang, Zhang, *Reconsidering the Performance of GAE in Link Prediction*, arXiv:2411.03845 / CIKM 2025。官方仓库 GraphPKU/Refined-GAE，项目记录 commit `5bcf00ee42134a31995bbc7bcc5359810aa99b6c`。
- 本次打开论文：GAE 编码器式 (1)(2)，点积解码式 (3)；GAE++ 使用正交初始化嵌入、线性传播，以及 Hadamard MLP 预测头。论文写明非线性放在 Hadamard Predictor，而不是夹在 MPNN 层之间。
- 代码：`analysis/lp_v2/refined_gae.py`。正交初始化嵌入，线性 GraphConv 传播，残差系数 0.1，Hadamard MLP，`mlp_layers=4`，`mlp_res=True`。
- 搜索：hidden/emb 128 或 256；按 Validation Standard AUC 选择。选中值见 `selected_hyperparameters.csv`。
- 预测头不是纯点积。因此不能用 GAE-dot 的恢复结果直接证明 Refined-GAE-adapted 机制。
- 忠实度：Adapted implementation。官方 DGL/OGB/CUDA 脚本本机未运行。论文公式与官方 `train_wo_feat.py` 的逐行等价性：部分核对，完整官方运行 Unverified。
