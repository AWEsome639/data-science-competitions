# Data Science Competitions

<p align="center">
  <a href="https://awesome639.github.io/repos.html"><img src="https://img.shields.io/badge/Repo%20map-13%20public-3D6BFF?style=flat-square" alt="Repo map"></a>
  <a href="https://awesome639.github.io/"><img src="https://img.shields.io/badge/Site-awesome639.github.io-12D6C4?style=flat-square" alt="Site"></a>
  <a href="https://github.com/AWEsome639"><img src="https://img.shields.io/badge/Profile-AWEsome639-2C5BFF?style=flat-square" alt="Profile"></a>
</p>

<p align="center">
  <img src="https://aka.doubaocdn.com/s/mwTO903sML" width="100%" alt="三级悬浮台阶，最高一级泛薄荷绿光">
</p>

<p align="center">
  <img src="https://aka.doubaocdn.com/s/wDy05oN9De" width="100%" alt="多层细线柱阵，两根柱顶泛薄荷绿光">
</p>

我在 Kaggle / DrivenData / 百度 AI Studio 上跑过的一些竞赛代码——
从 RSNA 膝关节 MRI 异常检测（`knee/`），到 Name That LLM（`name-that-llm/`）、
S6E10 满意度（`s6e10/`）与 AI Studio 基线/有监督两版（`ai-studio/`）。
**不是教程，是我实际提交过的版本。**

完整赛事清单与证据边界见 [COMPETITIONS.md](COMPETITIONS.md) —— 哪些有本地代码可复算、哪些只有平台结果，分开写清楚。

---

## 🦵 RSNA Knee Abnormality Detection（2026-10）

**官方榜：0.958 · Rank 366 / 6,132（top 6%）**

膝关节 MRI 异常检测 —— 多标签分类任务。

`knee/` 里是我用来给数据打标签和做集成（blend）的脚本：

| 文件 | 干什么 |
|---|---|
| `label_all.py` | 批量给训练数据打标签 |
| `label_vote.py` | 多轮投票合并标签（消噪声） |
| `llm_label_v2.py` | 用 LLM 辅助标注边界样本 |
| `batch_probe.py` | 批量探针：检查模型在各类别上的表现 |
| `llm_label_probe.py` | 标注质量的抽样校验 |

**核心思路**：公开方案复现 → 自己打标签补强 → 多模型 blend。
最难的不是模型，是**标签本身的质量** —— 医学影像的多标签特别容易标偏。

---

## 🌊 DrivenData Practice Competitions（2026-10）

`drivendata/` 里是几场练习赛的代码：

- **DengAI**（登革热预测）—— 时间序列 + 气候特征
- **Richter**（地震预测）—— 特征工程为主
- **Flu Shot**（疫苗接种预测）—— 分类
- **Pump**（水泵状态）—— 多分类 + 地理特征
- 另有 `conservision_*`（图像分类 blend）、`docs297_*` / `docs_v*`（论文摘要抽取 + LLM 改写）两组脚本，赛事名待补（见 COMPETITIONS.md）；`submit_upload.py` 是提交上传 helper（路径用 `SAFARI_JS_TAB` 环境变量指向本地脚本）。knee/ 与 docs 的 LLM 标注/改写脚本调用本地 helper，路径可用 `FREE_LLM_SH` 环境变量覆盖（默认 `~/.dsh/tools/free-llm.sh`）。

> 练习赛的价值在于**练手速**：同样的 pipeline 在多个数据集上跑一遍，
> 能快速发现自己的特征工程盲区。

---

## 分数从哪里来

本页每个分数都直接取平台结果页，不四舍五入、不拿本地 CV 代替线上分。
代码能复算的场次（`knee/`、`drivendata/`、`ai-studio/`、`name-that-llm/`、`s6e10/`）在仓里有实际提交过的脚本；只有平台结果、本地没有留下代码的场次，统一写在 [COMPETITIONS.md](COMPETITIONS.md) 的「仅平台结果」一栏，不混进来充数。

一条判据：翻得到脚本的算复算，翻不到的只算成绩。

---

## 🧾 一场比赛，怎么记进清单

进 [COMPETITIONS.md](COMPETITIONS.md) 之前，每一场先过三道闸：

1. **有没有脚本** —— 翻得到提交过的脚本，进「可复算」那一栏；翻不到，只进「仅平台结果」那一栏，两栏不混。
2. **分数拄哪里** —— 一律拄平台结果页的原值，不四舍五入。0.958 写成 0.96，就是换了一个分数。
3. **同一场几个版本** —— 只留最好的那次提交，中间版本不进清单。宁可少一行，也不凑数。

三道闸里最容易绕过的是第三条：多留几个版本看着像「更努力」，实际只是让清单变长、让读者分不清哪一行才算数。

<p align="center">
  <img src="https://aka.doubaocdn.com/s/hBR8HfykrU" width="100%" alt="三座极薄玻璃闸门立在一条细基线上，一片薄玻璃正穿过第三座，第三座内壁和薄片边缘透薄荷绿">
</p>

<p align="center"><i>三座薄闸门依次立着，薄片最后才穿过去——三道闸都过了，才进清单。外链为 30 天签票，到期需替换。</i></p>

---

## 说明

- 数据不在仓库里（体积太大 + 版权限制）
- 代码是当时的原始版本，有些是快速迭代出来的，不一定优雅
- 但**跑通了、提交过、有分数**

---

## 我学到的最重要三件事

1. **先修尺子再量东西** —— 本地 CV 不可信时，一切优化都是噪声
2. **公开方案复现 > 自己硬想** —— 站在别人肩上起步，再想怎么超过
3. **标签质量决定上限** —— 模型再强也补不回标错的数据

---

## 🧪 其他参赛代码

### AI Studio（2026-10）
`ai-studio/` —— 基线 + 有监督两版，看数据分布差异。

### Kaggle Name That LLM（2026-10 → 2027-01）
`name-that-llm/` —— 识别大模型输出。首笔 0.300，微调版 0.177（150 条提示词是硬瓶颈）。
> 学到一件事：**数据不够时，微调不如 few-shot。**

### Kaggle S6E10 满意度（2026-10）
`s6e10/` —— 最好 0.95792。伪标签会让 OOF 虚高，这个坑踩过。
> 学到一件事：**本地 CV 和线上分数背离时，先怀疑自己的验证方式。**


---

**Zile WANG · 王子乐**（自取英文名 Andrew Oscar） · 南方科技大学
