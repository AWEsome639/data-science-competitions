#!/usr/bin/env python3
"""docs297 v7：**摘要块定位（v6）+ 块内 NB-bigram 句序（他们的招）** —— 拾海 2026-10-06 夜
对照（都在我这条 200 篇留出上量）：lead-2400 0.08881 ｜ 我的块定位 0.09330 ｜ 他们的模型在他们的留出上报 0.11289。
"""
from pathlib import Path
import json, re, math, numpy as np, pandas as pd
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]; DC = ROOT/"data"/"docs297"
OUT = ROOT/"out"/"docs_v7"; OUT.mkdir(parents=True, exist_ok=True)

STOP_MARKERS = [r'^\s*1\.?\s+introduction', r'^\s*introduction\b', r'^\s*keywords?\b', r'^\s*key\s*words?\b',
                r'^\s*index terms\b', r'^\s*\d+\s*\.\s*[A-Z]', r'^\s*©', r'^\s*copyright',
                r'^\s*ccs concepts', r'^\s*acm reference format']
SW = set("a an the of to in and or for with on by as is are was were be been that this these those it its from at we our their they study paper article results result method methods using used show shown can may also such more than between within into".split())

def toks(s): return [w for w in re.findall(r"[a-z']+", s.lower()) if w not in SW and len(w) > 2]
def bgs(s):
    t = toks(s); return list(zip(t, t[1:]))
def r2(pred, gold):
    p, g = set(bgs(pred)), set(bgs(gold))
    if not p or not g: return 0.0
    ov = len(p & g)
    if not ov: return 0.0
    pr, rc = ov/len(p), ov/len(g)
    return 2*pr*rc/(pr+rc)

def abstract_block(text, cap=4000):
    lines = [l.strip() for l in re.split(r'\n+', text)]
    keep, started = [], False
    for l in lines:
        if not l: continue
        if l.startswith('#'):
            if l.lstrip('#').strip().lower().startswith('abstract'): started = True
            continue
        if any(re.search(m, l, flags=re.I) for m in STOP_MARKERS):
            if started or len(" ".join(keep)) > 400: break
            continue
        if re.match(r'^[A-Z][^.]{0,80}$', l) and not keep: continue
        started = True; keep.append(l)
        if len(" ".join(keep)) >= cap: break
    blk = " ".join(keep).strip()
    return blk if len(blk) >= 200 else re.sub(r'\s+', ' ', text).strip()

tr = pd.read_csv(DC/"train.csv"); te = pd.read_csv(DC/"test_features.csv")
rng = np.random.default_rng(0); hold = rng.permutation(len(tr))[:200]
fit = tr.drop(index=hold)
gm = Counter()
for s in fit['summary'].astype(str): gm.update(bgs(s))
tot, V = sum(gm.values()), len(gm)
def lp(b): return math.log((gm.get(b, 0) + 0.1) / (tot + 0.1*V))

def summarize(text, budget, use_nb=True, lam=1.0):
    blk = abstract_block(text)
    if not use_nb: return blk[:budget]
    S = [s.strip() for s in re.split(r'(?<=[.!?])\s+', blk) if len(s.strip()) >= 40]
    if not S: return blk[:budget]
    scored = []
    for i, s in enumerate(S):
        bl = bgs(s)
        if not bl: continue
        scored.append((i, s, sum(lp(b) for b in bl)/len(bl)))
    scored.sort(key=lambda x: -x[2])
    out, used, chosen = [], 0, set()
    for i, s, _ in scored:
        if used + len(s) > budget: continue
        bg = set(bgs(s))
        if lam < 1.0 and len(bg & chosen)/max(1, len(bg)) > 0.6: continue
        out.append((i, s)); chosen |= bg; used += len(s) + 1
        if used >= budget * 0.98: break
    out.sort(key=lambda x: x[0])
    return " ".join(s for _, s in out)

res = {}
for budget in (1600, 2000, 2400, 2800):
    ps = [summarize(tr['text'].iloc[i], budget) for i in hold]
    res[budget] = float(np.mean([r2(p, tr['summary'].iloc[i]) for p, i in zip(ps, hold)]))
    print(f"    块内NB budget={budget} → {res[budget]:.5f}", flush=True)
best_b = max(res, key=res.get)
print(f"★ docs v7 = {res[best_b]:.5f}（budget={best_b}）｜ 我 v6 块定位 0.09330 ｜ lead 0.08881 ｜ 他们报 0.11289（不同留出）", flush=True)
sub = pd.DataFrame({"paper_id": te['paper_id'], "summary": [summarize(t, best_b) for t in te['text']]})
sub.to_csv(OUT/"submission.csv", index=False)
(OUT/"cv.json").write_text(json.dumps({"grid": {str(k): v for k, v in res.items()}, "best": {"r2": res[best_b], "budget": best_b},
                                       "v6": 0.09330, "lead": 0.08881, "their_best_their_holdout": 0.11289}, ensure_ascii=False, indent=2))
print("→", OUT/"submission.csv", flush=True)
