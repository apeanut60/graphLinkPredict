# 实现说明

完整版本见 `analysis/phase1_v2/model_integration/implementation_notes.md`。

- node2vec：自行复现二阶偏置游走 + gensim skip-gram + 逻辑回归。
- Refined-GAE-adapted：按 GraphPKU/Refined-GAE `5bcf00ee42134a31995bbc7bcc5359810aa99b6c` 的无特征 GAE++ 结构做 PyTorch 适配。
- OCN：按 qingpingmo/OCN `530c142779f3039fd978e97a2e775426d9d3d49f` 的 `cn5` 做适配，不是 OCNP，也不是 L3-norm。
