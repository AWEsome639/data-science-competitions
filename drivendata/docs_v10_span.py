#!/usr/bin/env python3
"""docs297 v10：**换"块"的取法**（不再只靠 block_span）—— 拾海 2026-10-07
现状：块内 NB 三轮调参到 0.21716（同尺子，纯 NB 0.17418）。本脚本试**四种更稳的"块"定义**：
  A 现用 block_span（跳标题/作者，切到 Introduction）
  B block_span ＋ **去掉括号引用**后选句
  C 全文前 60% 句子里选（不用块）
  D 块内句子 ＋ **首句必选**（摘要第一句常是总起）
每种都出提交文件，取本地最优进明日队列。
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import docs_v3 as v3, docs_v8 as v8
D = ROOT/"data"/"docs297"; tr = pd.read_csv(D/"train.csv"); te = pd.read_csv(D/"test_features.csv")
score = v3.fit_nb(tr["text"].tolist(), tr["summary"].tolist(), alpha=0.08, max_sent=45)
rng = np.random.default_rng(0); hold = rng.permutation(len(tr))[:200]
CITE = re.compile(r"\([^()]{0,80}?(19|20)\d{2}[a-z]?[^()]{0,40}?\)|\[\d{1,3}\]")
def cand(text, how):
    t = str(text)
    if how == "C":
        ss = v3.sents(t); return ss[:int(len(ss)*0.6)]
    s0, s1 = v8.block_span(t); blk = t[s0:s1]
    if how == "B": blk = CITE.sub(" ", blk)
    raw = v3.re.sub(r"\s+", " ", blk)
    ss = [s.strip() for s in v3.SPLIT.split(raw) if 20 <= len(s.strip()) <= 600][:200]
    return ss
def pick(text, how, budget=1100):
    ss = cand(text, how); sc = []
    for j, s in enumerate(ss):
        bs = v3.bgs(v3.toks(s))
        if bs: sc.append((float(np.mean([score.get(b, -3.0) for b in bs])), j, s))
    sc.sort(key=lambda x: -x[0]); out, cur = [], 0
    if how == "D" and ss and ss[0] not in [s for _v,_j,s in out]:
        out.append(ss[0]); cur += len(ss[0])
    for _v, _j, s in sc:
        if cur >= budget: break
        out.append(s); cur += len(s)
    return " ".join(out)
res = {}
for how in ("A","B","C","D"):
    got = [pick(tr["text"].iloc[i], how) for i in hold]
    a = float(np.mean([v3.r2(g, tr["summary"].iloc[i]) for g, i in zip(got, hold)]))
    res[how] = round(a, 5); print(f"  {how}: 本地 200 篇留出 = {a:.5f}", flush=True)
    out = ROOT/"out"/f"docs_v10{how}"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"paper_id": te["paper_id"], "summary": [pick(t, how) for t in te["text"]]}).to_csv(out/"submission.csv", index=False)
best = max(res, key=res.get)
json.dump({"res": res, "best": best}, open(ROOT/"out"/"docs_v10_best.json","w"), indent=1)
print(f"  ★ 最优 {best}（{res[best]}） → out/docs_v10{best}/submission.csv", flush=True)
