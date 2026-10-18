#!/usr/bin/env python3
"""docs297 v19：**预算方向确认后的下一批**（拾海 2026-10-09 08:2x）
榜上证据：NB2000 = 0.1261 → **NB2200 = 0.1263**（新最好）⇒ 预算加大有效 ⇒ 继续往上探。
三笔：NB2400 / NB2600 / HY800_2400（导语 800 ＋ 预算 2400 的组合）
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path('.').resolve(); sys.path.insert(0, str(ROOT/'src'))
import docs_v3 as v3
tr = pd.read_csv('data/docs297/train.csv'); te = pd.read_csv('data/docs297/test_features.csv')
score = v3.fit_nb(tr['text'].tolist(), tr['summary'].tolist(), alpha=0.5, max_sent=45)
OUT = ROOT/'out'/'docs_v19'
specs = {
 "A_NB2400":    lambda t: v3.nb_select(t, score, 2400),
 "B_NB2600":    lambda t: v3.nb_select(t, score, 2600),
 "C_HY800_2400":lambda t: v3.nb_select(t, score, 2400, head=v3.lead_summary(t, 800)),
}
for tag, fn in specs.items():
    d = pd.DataFrame({"paper_id": te["paper_id"], "summary": [fn(str(t)) for t in te["text"]]})
    p = OUT/tag; p.mkdir(parents=True, exist_ok=True); d.to_csv(p/"submission.csv", index=False)
    print(f"  {tag}: 中位 {d.summary.str.len().median():.0f} 字符", flush=True)
