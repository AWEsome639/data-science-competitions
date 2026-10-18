#!/usr/bin/env python3
"""docs297 v20：**预算方向再推两档**（拾海 2026-10-09，榜上已确认 2000→2200 有效）
三笔：NB2800 / NB3000 / HY800_2600（导语＋大预算的组合）
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path('.').resolve(); sys.path.insert(0, str(ROOT/'src'))
import docs_v3 as v3
tr = pd.read_csv('data/docs297/train.csv'); te = pd.read_csv('data/docs297/test_features.csv')
sc = v3.fit_nb(tr['text'].tolist(), tr['summary'].tolist(), alpha=0.5, max_sent=45)
OUT = ROOT/'out'/'docs_v20'
for tag, fn in (("A_NB2800", lambda t: v3.nb_select(t, sc, 2800)),
                ("B_NB3000", lambda t: v3.nb_select(t, sc, 3000)),
                ("C_HY800_2600", lambda t: v3.nb_select(t, sc, 2600, head=v3.lead_summary(t, 800)))):
    d = pd.DataFrame({"paper_id": te["paper_id"], "summary": [fn(str(t)) for t in te["text"]]})
    p = OUT/tag; p.mkdir(parents=True, exist_ok=True); d.to_csv(p/"submission.csv", index=False)
    print(f"  {tag}: 中位 {d.summary.str.len().median():.0f} 字符", flush=True)
