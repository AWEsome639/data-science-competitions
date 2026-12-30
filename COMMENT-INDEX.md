# 评论索引 · 51 条技术笔记绑在哪枚 issue 下

2026-12-30 一次性写下的 51 条评论，全部落在本仓已有的十四枚 issue 下。这张表是为了不用逐枚点开就能找到哪条在哪：

| issue | 条数 | 每一条讲什么 |
| --- | --- | --- |
| [#1](https://github.com/AWEsome639/data-science-competitions/issues/1) 84 场后三条经验 | 5 | 切分要在建模前定死（换切法要重跑三件）· 排行榜当低信噪比采样（空提交基线、同文件重复提）· 读数据与调参的时间预算（`NOTES-data.md` 三问）· 复现的三层验收 L1/L2/L3 · 被否决的方向也要留一行理由 |
| [#2](https://github.com/AWEsome639/data-science-competitions/issues/2) 标签消噪 | 4 | κ 是上限证明而非装饰（分层抽 60 例）· 两人读＋第三人仲裁只在分歧时介入（仲裁者不得是前两人之一）· 软硬标签取决于系统性错还是随机错 · 标签定义改动逐行记入 `LABELS-CHANGELOG.md` |
| [#3](https://github.com/AWEsome639/data-science-competitions/issues/3) 两个钟与 Bonferroni | 4 | 先把假设数写下来再跑（写 `hypotheses.md`）· 不成立不等于无效应（给区间与所需样本量）· 家数按实际跑过的全部测试算 · 结论的真产物是优先级清单 |
| [#4](https://github.com/AWEsome639/data-science-competitions/issues/4) `label_all.py` | 4 | 幂等且以内容哈希为键（键要代表内容不要代表行号）· 失败样本进表的 `status` 列 · 检查点粒度与速率异常识别 · 每批随机快照连同 prompt 与模型名存表头 |
| [#5](https://github.com/AWEsome639/data-science-competitions/issues/5) `label_vote.py` | 3 | 投票前提是错误近似独立（全票一致子集重读，推翻率 >5% 就去改定义）· 奇数票为了可识别（看相对随机一致率的增量）· 噪声模型的真正产物是转移矩阵 |
| [#6](https://github.com/AWEsome639/data-science-competitions/issues/6) `llm_label_v2.py` | 4 | 停在候选生成与分歧标记，不进终审 · 别将类别名按序排进 prompt（打乱并记映射）· 三次采样优于一个长 prompt（记下不一致样本）· 用 κ 不用 accuracy |
| [#7](https://github.com/AWEsome639/data-science-competitions/issues/7) 两个探针脚本 | 4 | 故障注入证伪探针（能报才算合格）· 用已知答案的合成数据与完全随机标签校准（CV 明显高于 0.5 就是泄漏）· `probe.json` 当数据集属性 · 做成命令行入口挂到拉数据后 |
| [#8](https://github.com/AWEsome639/data-science-competitions/issues/8) RSNA 0.958 | 3 | 预处理差异是第一杀手（插值／间距／归一化，逐像素比对）· 先读 config 再读论文（seed、size、batch、lr、folds、tta）· 复现目标是可归因基线（逐项换回看差值） |
| [#9](https://github.com/AWEsome639/data-science-competitions/issues/9) drivendata 四场 | 3 | 将差异项列成五行表（复用边界取决于指标与缺失语义）· 练习赛的产出是负结果（单列不混进名次）· metric 方向随函数返回，不硬编码 max/min |
| [#10](https://github.com/AWEsome639/data-science-competitions/issues/10) ai-studio 两版 | 3 | 训练／测试单变量分布对照（差 2σ 先理解再建模）· 将预处理算不算说清（列一张小表）· 两版写成一个 `VARIANT` 开关，不开第二个 notebook |
| [#11](https://github.com/AWEsome639/data-science-competitions/issues/11) Name That LLM | 3 | 小样本微调的假收敛（看输出熵下降速度）· 首笔基线当门槛（两个标准差以上才算超过）· 诊断按便宜到贵排序（标签对齐→tokenizer→loss→容量） |
| [#12](https://github.com/AWEsome639/data-science-competitions/issues/12) S6E10 伪标签 | 4 | 伪标签将 test 带进 OOF 的机制（评估表加 `uses_test` 列）· `oof_clean` 与 `oof_pseudo` 并排 · 阀值按类分位而非全局 0.9 · 分数是完成证据不是能力证据 · 类别不平衡下的 OOF 定义要重算 |
| [#13](https://github.com/AWEsome639/data-science-competitions/issues/13) 三分类 | 3 | 判据要能机械判定（入口／产出／文档三问）· 加 `可复现程度` 三档 · 展示强度与证据强度对齐 |
| [#14](https://github.com/AWEsome639/data-science-competitions/issues/14) 三个数字口径 | 4 | 逐项拆分母（84 报名 / 18 名次 / 前 3.7%）· 数字只在一处定义，改动走修订记录 · 前 3.7% 有时机成分 · 报名数与提交数分开标题 |

## 按事情查（从「我要做哪一步」反查）

上面那张表按 issue 排，适合已经知道要看哪枚的人。这一张倒过来：左边是此刻手上要做的事，右边是先读哪几条。

| 此刻要做的事 | 先读这几条 |
| --- | --- |
| 开赛前定一份能对上的基线 | #1 切分要在建模前定死 · #1 空提交基线 · #1 读数据与调参的时间预算 |
| 拿到一批弱标签，要消噪 | #2 κ 是上限证明 · #2 仲裁者不得是前两人之一 · #5 错误近似独立 · #5 噪声模型的产物是转移矩阵 |
| 复现一个公开方案，想对分数 | #8 预处理差异是第一杀手 · #8 先读 config 再读论文 · #1 三层验收 L1/L2/L3 |
| 做批量标注脚本，怕重跑出错 | #4 以内容哈希为键 · #4 失败样本进 `status` 列 · #4 检查点粒度与速率异常 |
| 写 LLM 标注，想让它别顺着猜 | #6 停在候选生成不进终审 · #6 别将类别名按序排进 prompt · #6 三次采样优于一个长 prompt |
| 怀疑分数提升是假的 | #12 伪标签将 test 带进 OOF · #12 `oof_clean` 与 `oof_pseudo` 并排 · #11 小样本微调的假收敛 |
| 做全量与单类评估 | #12 类别不平衡下的 OOF 定义 · #12 阀值按类分位 · #12 分数是完成证据不是能力证据 |
| 要判断一个实验值不值得做 | #3 先把假设数写下来 · #3 家数按实际跑过的全部测试算 · #3 结论的真产物是优先级清单 |
| 给仓库装自检 | #7 故障注入证伪探针 · #7 已知答案的合成数据校准 · #7 `probe.json` 当数据集属性 |
| 一页项目叙述要写得站得住 | #13 判据要能机械判定 · #13 加 `可复现程度` 三档 · #13 展示强度与证据强度对齐 |
| 报数字，怕口径被拆 | #14 逐项拆分母 · #14 数字只在一处定义 · #14 报名数与提交数分开标题 |
| 练习赛的成绩该怎么写 | #9 将差异项列成五行表 · #9 练习赛的产出是负结果 · #10 两版写成一个 `VARIANT` 开关 |

## 一句话

这些评论不是对 issue 的回应，而是将 issue 标题里的那个环节讲成可执行的一步。每条独立成题，可单独引用。

事实边界：本仓所有数字（84、18、前 3.7%、0.95792、0.958、0.177、0.300、394、355）均取自已发布的 README 与台账，本文件未新增任何数字。
