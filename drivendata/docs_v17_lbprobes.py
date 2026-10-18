#!/usr/bin/env python3
"""docs297 v17：围绕**榜上真正最好那一族**做受控 A/B/C（拾海 2026-10-08 晨）
证据链（全部来自榜分，不采信本机尺子）：
  NB2000(alpha0.5, max_sent45) = **0.1261 ← 现行最好**｜同族"改进"(0.25/1800) = 0.1250 ❌
  lead2400 = 0.1151｜block+1100 = 0.1183｜LLM 生成 = 0.0998/0.1048 ❌
三笔（各只动一处）：
  A `HY800_2000`：NB2000 ＋ **开头导语 800 字符**（本机曾给 0.12464，榜上未验）
  B `NB2200`    ：NB2000 的预算微调（1600→0.1286 / 2000→0.1288 / 2400→0.1274，取中间）
  C `NB2000c80` ：候选句从 45 放宽到 80（让更多句子进入排序）
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path('.').resolve(); sys.path.insert(0, str(ROOT/'src'))
import docs_v3 as v3
tr = pd.read_csv('data/docs297/train.csv'); te = pd.read_csv('data/docs297/test_features.csv')
score = v3.fit_nb(tr['text'].tolist(), tr['summary'].tolist(), alpha=0.5, max_sent=45)   # ★ 0.1261 那版的 alpha
OUT = ROOT/'out'/'docs_v17'
specs = {
 "A_HY800_2000": lambda t: v3.nb_select(t, score, 2000, head=v3.lead_summary(t, 800)),
 "B_NB2200":     lambda t: v3.nb_select(t, score, 2200),
 "C_NB2000c80":  lambda t: v3.nb_select(t, score, 2000, cand_sent=80),
}
for tag, fn in specs.items():
    d = pd.DataFrame({"paper_id": te["paper_id"], "summary": [fn(str(t)) for t in te["text"]]})
    p = OUT/tag; p.mkdir(parents=True, exist_ok=True)
    d.to_csv(p/"submission.csv", index=False)
    print(f"  {tag}: {len(d)} 行｜中位 {d.summary.str.len().median():.0f} 字符", flush=True)
