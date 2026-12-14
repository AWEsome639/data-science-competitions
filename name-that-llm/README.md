# Kaggle Name That LLM

判断一段文字是哪个大模型写的（18 分类；train 150 提示词 × 18 模型 = 2700 条）。
结果与教训见仓库根 [README](../README.md)（首笔 0.300，微调版 0.177）。

| 目录 | 是什么 |
|---|---|
| `kernel/` | TF-IDF（词 1-2 gram + 字符 3-5 gram）+ 文体特征，LogReg / SGD / ComplementNB 概率平均 |
| `kernel-ft/` | 微调版（默认 `roberta-base`，`NTLLM_MODEL` 可覆盖）；无 GPU 时回退 TF-IDF 基线 |
| `kernel-infer/` | 禁网推理内核：用 `kernel_sources` 挂载的微调权重，找不到权重自动回退 TF-IDF + 文体特征；输出 `submission.parquet` |

数据不在仓库里；脚本在 Kaggle 上从 `/kaggle/input` 找 `train.csv`，
本地干跑可用 `NTLLM_ROOT` 指向数据目录（`kernel/`、`kernel-ft/`）。
