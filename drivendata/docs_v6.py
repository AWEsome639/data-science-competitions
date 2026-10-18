#!/usr/bin/env python3
"""docs297 v6：**精确定位摘要块**（跳过标题/作者，切到 Introduction/关键词之前）—— 拾海 2026-10-06 夜
依据：金标 = 论文摘要，而摘要在正文最前面（两版全局挑选都输给 lead，说明"位置"就是最强特征）。
v6 只做一件事：把"开头那一段"切得更准，再按长度预算截断。
"""
from pathlib import Path
import json, re, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; DC = ROOT/"data"/"docs297"
OUT = ROOT/"out"/"docs_v6"; OUT.mkdir(parents=True, exist_ok=True)

STOP_MARKERS = [
    r'^\s*1\.?\s+introduction', r'^\s*introduction\b', r'^\s*keywords?\b', r'^\s*key\s*words?\b',
    r'^\s*abstract\b', r'^\s*index terms\b', r'^\s*\d+\s*\.\s*[A-Z]', r'^\s*©', r'^\s*copyright',
    r'^\s*ccs concepts', r'^\s*acm reference format', r'^\s*1\s+introduction',
]

def bgs(s):
    t = [w for w in re.findall(r"[a-z']+", s.lower()) if len(w) > 2]
    return set(zip(t, t[1:]))
def rouge2_f1(pred, gold):
    p, g = bgs(pred), set(bgs(gold))
    if not p or not g: return 0.0
    ov = len(p & g)
    if not ov: return 0.0
    pr, rc = ov/len(p), ov/len(g)
    return 2*pr*rc/(pr+rc)

def abstract_block(text, budget=2400):
    lines = [l.strip() for l in re.split(r'\n+', text)]
    keep = []
    started = False
    for l in lines:
        if not l: continue
        if l.startswith('#'):                       # 标题行
            low = l.lstrip('#').strip().lower()
            if low.startswith('abstract'): started = True
            continue
        if any(re.search(m, l, flags=re.I) for m in STOP_MARKERS):
            if started or len(" ".join(keep)) > 400: break
            continue
        if re.match(r'^[A-Z][^.]{0,80}$', l) and len(keep) == 0:   # 题目/作者块（无句号短行）
            continue
        started = True
        keep.append(l)
        if len(" ".join(keep)) >= budget * 1.6: break
    block = " ".join(keep).strip()
    if len(block) < 200:                            # 兜底：直接用原文开头
        block = re.sub(r'\s+', ' ', text).strip()
    return block[:budget]

tr = pd.read_csv(DC/"train.csv"); te = pd.read_csv(DC/"test_features.csv")
rng = np.random.default_rng(0); hold = rng.permutation(len(tr))[:200]
rows = []
for budget in (1600, 2000, 2400, 2800):
    ps = [abstract_block(tr['text'].iloc[i], budget) for i in hold]
    r = float(np.mean([rouge2_f1(p, tr['summary'].iloc[i]) for p, i in zip(ps, hold)]))
    rows.append((r, budget)); print(f"    budget={budget} → {r:.5f}", flush=True)
lead = [str(tr['text'].iloc[i])[:2400] for i in hold]
r_lead = float(np.mean([rouge2_f1(p, tr['summary'].iloc[i]) for p, i in zip(lead, hold)]))
best = max(rows)
print(f"★ docs v6 最优 = {best[0]:.5f}（budget={best[1]}）｜ lead-2400 = {r_lead:.5f} ｜ 他们 0.11289 ｜ 我 v4 0.09306 / v5 0.07391", flush=True)
sub = pd.DataFrame({"paper_id": te['paper_id'], "summary": [abstract_block(t, best[1]) for t in te['text']]})
sub.to_csv(OUT/"submission.csv", index=False)
(OUT/"cv.json").write_text(json.dumps({"best": {"r2": best[0], "budget": best[1]}, "lead": r_lead,
                                       "their_best": 0.11289, "v4": 0.09306, "v5": 0.07391}, ensure_ascii=False, indent=2))
print("→", OUT/"submission.csv", flush=True)
