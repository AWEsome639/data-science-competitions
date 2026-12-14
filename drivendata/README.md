# DrivenData 练习赛脚本

40 个脚本按文件名前缀分组；赛事背景与证据边界见仓库根
[README](../README.md) 与 [COMPETITIONS.md](../COMPETITIONS.md)。
数据不在仓库里，脚本是当时提交/迭代的原始版本。

| 前缀 | 组 | 文件 |
|---|---|---|
| `dengai_*` | DengAI 登革热预测（时间序列 + 气候特征） | baseline / v2 / ablate / nolag / ts_cv |
| `richter_*` | Richter 地震预测 | v4 / fold / fold2 / summarize_b0 |
| `flu_*` | Flu Shot 疫苗接种预测 | baseline / v4 / v5 |
| `pump_*` | Pump 水泵状态 | baseline / ens / groupkfold / v3 / v3b |
| `conservision_*` | 图像分类 blend（赛事名待补） | blend / blend2 / blend_rank / clip_l / head_cv / reg_grid |
| `docs297_*`、`docs_v*` | 论文摘要抽取 + LLM 改写（赛事名待补） | docs297 四版；docs_v3–v20 多轮迭代，`docs_v12c_llm.py`、`docs_v15_len.py` 调用本地 LLM helper（`FREE_LLM_SH` 覆盖） |
| `submit_upload.py` | 提交上传 helper | Safari helper 路径用 `SAFARI_JS_TAB` 环境变量指向 |
