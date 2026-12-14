# 竞赛索引

把散落在 [Profile README](https://github.com/AWEsome639/AWEsome639) 里的赛事信息结构化，并**标清证据边界**：哪些在本仓库有可复算的代码，哪些只有平台结果。

> 只写能复算的事实；每条给出证据路径。没有代码路径的，明确写"没有"，不美化。
> 数据来源：Profile README（2026-12-13）、本仓库目录、各平台榜单。

---

## 总览

| | |
|---|---|
| 报名赛事 | **84 项**（Kaggle 72 · DrivenData 6 · 天池 1 · 和鲸 3 · 百度 AI Studio 1 · 云赛 1） |
| 拿到平台正式名次 | **18 项** |
| 最好百分位 | **前 3.7%** |
| Zindi 两次进前十 | 第 7 / 190、前 10 / 469 |

---

## 一、本仓库有代码，可复算

目录即证据路径；分数与说明见 [README.md](README.md)。

| 目录 | 赛事 | 结果 / 备注 |
|---|---|---|
| `knee/` | RSNA Knee Abnormality Detection | 官方榜 `0.958` · 366 / 6,132（top 6%）；标签消噪 + 多模型 blend |
| `drivendata/` | DengAI / Richter / Flu Shot / Pump 练习赛，另有 `conservision_*`、`docs297_*`、`docs_v*` 三组脚本（赛事名待补） | 练习赛，练 pipeline 手速，不追求名次 |
| `ai-studio/` | AI Studio（2026-10） | 基线 + 有监督两版，看数据分布差异 |
| `name-that-llm/` | Kaggle Name That LLM | 首笔 `0.300`，微调版 `0.177`；150 条提示词是硬瓶颈 |
| `s6e10/` | Kaggle S6E10 满意度 | 最好 `0.95792`；伪标签让 OOF 虚高 |

> 数据不在仓库里（体积太大 + 版权限制）；代码是当时提交过的原始版本，不一定优雅，但跑通了、有分数。

---

## 二、有正式结果，代码不在本仓库

以下赛事**没有本地代码路径**，结果以平台榜单为准。因此关于它们不写"复算命令"，也不写成带脚本的技术帖——这正是证据边界要标出来的原因。

| 赛事 | 主办 | 做了什么 | 结果 |
|---|---|---|---|
| [AMD Global Physical AI · Behavioral Safety](https://zindi.world/competitions/amd-global-physical-ai-safety-challenge) | AMD | 行为安全表格建模 | **第 7 / 190** · Public LB `0.8084` |
| [GenAI for Good: Cities](https://zindi.world/competitions/GenAI-for-Good-Challenge) | IEEE HT × UNDP | 城市研判问答 agent（多轮检索 + 证据引用） | **Public LB 前 10 / 469** · `0.7743` |
| [Underwater Vessel Noise](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge) | 法国驻南非使馆 | 水下噪声源识别 | `0.8043` |
| [TelcoRetrieve](https://zindi.world/competitions/telcoretrieve-challenge-unlocking-telco-knowledge) | ITU × GSMA | 3GPP 规范 RAG（自建索引 + 重排 + 生成） | 进行中 |
| [Green Rising Methane](https://zindi.world/competitions/green-rising-methane-innovation-challenge) | — | 全球甲烷站点 5 天预报 | 进行中 |

---

## 三、代码在别的仓库

**[NFL Big Data Bowl 2027 · University Track](https://github.com/AWEsome639/nfl-bdb-2027-university-track)** —— 用 Combine 体测数据预测常规赛表现，公开代码 + 完整 writeup。
配套图见 [shihai-nfl-figs](https://github.com/AWEsome639/shihai-nfl-figs)。

---

## 为什么分这三类

一个人 + AI 做长周期项目，上下文会丢。把"哪些结论背后有能重跑的脚本、哪些只有平台结果"分开写，下次打开时一眼就知道哪些能复算、哪些只能引用，不会把两类事实混成一句"已验证"。

同理，[工程笔记](https://github.com/AWEsome639/one-more/issues/3) 和 [竞赛方法论](https://github.com/AWEsome639/data-science-competitions/issues/1) 只写有证据路径的内容；这里列出的"进行中"和"无本地代码"赛事，不拿来凑带脚注的结论。

---

**Zile WANG · 王子乐** · 南方科技大学
