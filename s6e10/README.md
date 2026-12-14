# Kaggle Playground S6E10 满意度

二分类 AUC（目标 `satisfaction` 是布尔）。最好 0.95792，教训见仓库根
[README](../README.md)（伪标签会让 OOF 虚高）。

| 目录 | 是什么 |
|---|---|
| `kernel/` | v3：13 个特征，三模型（LightGBM / HistGB / XGBoost）× 5 折，按 OOF AUC 加权的秩平均 |
| `kernel-v4/` | v4：伪标签 + 目标编码 + CatBoost，融合权重用爬山法在 OOF 上选 |

数据不在仓库里；脚本在 Kaggle 上从 `/kaggle/input` 找 `train.csv`。
