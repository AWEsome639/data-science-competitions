#!/usr/bin/env python3
"""docs297 v9b：围着最优点（alpha0.25/budget1600/lo30）细扫 —— 拾海 2026-10-07"""
import sys, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import docs_v3 as v3, docs_v8 as v8
D = ROOT/"data"/"docs297"; tr = pd.read_csv(D/"train.csv"); te = pd.read_csv(D/"test_features.csv")
rng = np.random.default_rng(0); hold = rng.permutation(len(tr))[:200]
def ev(score, budget, lo, hi=600, cap=200):
    got = []
    for i in hold:
        s0, s1 = v8.block_span(tr["text"].iloc[i]); raw = v3.re.sub(r"\s+", " ", str(tr["text"].iloc[i])[s0:s1])
        ss = [s.strip() for s in v3.SPLIT.split(raw) if lo <= len(s.strip()) <= hi][:cap]
        sc = [(float(np.mean([score.get(b, -3.0) for b in v3.bgs(v3.toks(s))])), j, s) for j, s in enumerate(ss) if v3.bgs(v3.toks(s))]
        sc.sort(key=lambda x: -x[0]); out, cur = [], 0
        for _v, _j, s in sc:
            if cur >= budget: break
            out.append(s); cur += len(s)
        got.append(" ".join(out))
    return float(np.mean([v3.r2(g, tr["summary"].iloc[i]) for g, i in zip(got, hold)]))
rows = []
for alpha in (0.05, 0.08, 0.10, 0.15):
    score = v3.fit_nb(tr["text"].tolist(), tr["summary"].tolist(), alpha=alpha, max_sent=45)
    for budget in (900, 1100, 1300, 1500):
        for lo in (10, 20):
            a = ev(score, budget, lo); rows.append(dict(alpha=alpha, budget=budget, lo=lo, score=round(a,5)))
            print(f"  a={alpha} b={budget} lo={lo} → {a:.5f}", flush=True)
rows.sort(key=lambda r: -r["score"]); print("  ★ 前3:", json.dumps(rows[:3]), flush=True)
b = rows[0]; score = v3.fit_nb(tr["text"].tolist(), tr["summary"].tolist(), alpha=b["alpha"], max_sent=45)
def pick(text):
    s0, s1 = v8.block_span(text); raw = v3.re.sub(r"\s+", " ", str(text)[s0:s1])
    ss = [s.strip() for s in v3.SPLIT.split(raw) if b["lo"] <= len(s.strip()) <= 600][:200]
    sc = [(float(np.mean([score.get(x, -3.0) for x in v3.bgs(v3.toks(s))])), j, s) for j, s in enumerate(ss) if v3.bgs(v3.toks(s))]
    sc.sort(key=lambda x: -x[0]); out, cur = [], 0
    for _v, _j, s in sc:
        if cur >= b["budget"]: break
        out.append(s); cur += len(s)
    return " ".join(out)
out = ROOT/"out"/"docs_v9b"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"paper_id": te["paper_id"], "summary": [pick(t) for t in te["text"]]}).to_csv(out/"submission.csv", index=False)
json.dump({"best": b, "top3": rows[:3]}, open(out/"meta.json","w"), indent=1)
print(f"  ✅ {out/'submission.csv'}", flush=True)
