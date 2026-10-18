#!/usr/bin/env python3
"""docs297 v8：**NB 打分 × 摘要块** 两个变体 —— 拾海 2026-10-07
已知：另一会话 NB-bigram(budget2000, alpha0.25) 线上 0.1261（最好）；我的"摘要块截断"线上 0.1158。
本赛**本地留出与榜分负相关**，所以不靠本地选，两个变体都出文件，明天各交一次。
 A：候选句**限制在摘要块内** + NB 打分选句
 B：全篇候选 + NB 打分，**块内句子加权**（0.15）
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import docs_v3 as v3                                    # 复用他们的 NB 打分/断句
DATA = ROOT/"data"/"docs297"

STOP = [r'^\s*1\.?\s+introduction', r'^\s*introduction\b', r'^\s*keywords?\b', r'^\s*key\s*words?\b',
        r'^\s*index terms\b', r'^\s*\d+\s*\.\s*[A-Z]', r'^\s*©', r'^\s*copyright',
        r'^\s*ccs concepts', r'^\s*acm reference format']
def block_span(text):
    """返回摘要块的字符区间 (start, end)：跳标题/作者，切到 Introduction/关键词之前"""
    lines = [l.strip() for l in re.split(r'\n+', str(text))]
    pos, start, end, started = 0, None, None, False
    for l in lines:
        if l:
            if l.startswith('#'):
                if l.lstrip('#').strip().lower().startswith('abstract'):
                    started = True; start = pos
                pos += len(l) + 1; continue
            if any(re.search(m, l, flags=re.I) for m in STOP):
                if started or (start is not None and pos - start > 400): end = pos; break
                pos += len(l) + 1; continue
            if re.match(r'^[A-Z][^.]{0,80}$', l) and start is None:
                pos += len(l) + 1; continue
            if start is None: start = pos
            started = True
        pos += len(l) + 1
    if start is None: start = 0
    if end is None: end = len(str(text))
    return start, end

def main():
    tr = pd.read_csv(DATA/"train.csv"); te = pd.read_csv(DATA/"test_features.csv")
    score = v3.fit_nb(tr["text"].tolist(), tr["summary"].tolist(), alpha=0.25, max_sent=45)
    def pick_A(text, budget=2000):
        s0, s1 = block_span(text)
        blk = str(text)[s0:s1]
        return v3.nb_select(blk, score, budget, cand_sent=2000)
    def pick_B(text, budget=2000, bonus=0.15):
        s0, s1 = block_span(text)
        ss = v3.sents(text)
        pos, inside = 0, []
        for s in ss:                                    # 粗略判断该句是否落在块内
            i = str(text).find(s, pos); pos = max(pos, i + len(s))
            inside.append(s0 <= i < s1)
        scored = []
        for i, s in enumerate(ss[:45]):
            bs = v3.bgs(v3.toks(s))
            if not bs: continue
            val = float(np.mean([score.get(b, -3.0) for b in bs])) + (bonus if inside[i] else 0.0)
            scored.append((val, i, s))
        scored.sort(key=lambda x: -x[0])
        out, cur = [], 0
        for val, i, s in scored:
            if cur >= budget: break
            out.append(s); cur += len(s)
        return " ".join(out)
    rng = np.random.default_rng(0); hold = rng.permutation(len(tr))[:200]
    for tag, fn in (("A 块内NB", pick_A), ("B 块加权", pick_B)):
        got = [fn(tr["text"].iloc[i]) for i in hold]
        sc = float(np.mean([v3.r2(g, tr["summary"].iloc[i]) for g, i in zip(got, hold)]))
        print(f"  {tag}: 本地 200 篇留出 ROUGE-2 = {sc:.5f}", flush=True)
        sub = pd.DataFrame({"paper_id": te["paper_id"], "summary": [fn(t) for t in te["text"]]})
        out = ROOT/"out"/f"docs_v8{tag[0]}"; out.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out/"submission.csv", index=False)
        print(f"    → {out/'submission.csv'}（平均 {sub['summary'].str.len().mean():.0f} 字符）", flush=True)
    print("  ⚠️ 本赛本地留出与榜分负相关（我的块 0.0933→0.1158 vs 他们 NB 0.1129→0.1261）⇒ 两个都备着，明天各交一次", flush=True)

if __name__ == "__main__":
    main()
