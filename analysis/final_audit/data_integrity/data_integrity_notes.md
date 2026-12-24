# 数据完整性与泄漏核对

- Facebook：4039 节点，88234 边，SHA256 `125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7`。平均度 43.691，平均聚类系数 0.6055。
- LastFM：7624 节点，27806 边，SHA256 `548eacff61bff564ab5007831fa4a7a30e1a3956075ffd24e43310ed33555842`。平均度 7.294，平均聚类系数 0.2194。完整图无孤立点。
- 五个种子的 60/20/10/10 划分互斥，并集等于完整边集；验证/测试边不进入 Structure Graph。
- 冻结 `candidates.npz` 与重新执行的 `split_edges` 一致。
- LastFM Structure Graph 每种子约 933–980 个孤立点；测试正边含孤立端点比例约 0.110–0.122。
- 完整已知边只用于排除假负例，不进入特征或消息传播。详见 `information_boundary.csv`。
