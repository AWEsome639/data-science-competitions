#!/usr/bin/env python3
"""297 抽取式摘要 —— 快速比较几种策略（在 train 留出集上算 ROUGE-2 F1）。

只跑 120 篇（够看出方向），每篇缓存句子与 bigram，避免重复分词。
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[a-z0-9]+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def toks(t):
    return WORD.findall(str(t).lower())


def bgs(t):
    return list(zip(t, t[1:]))


def r2(pred, ref):
    p, r = toks(pred), toks(ref)
    if len(p) < 2 or len(r) < 2:
        return 0.0
    pc, rc = Counter(bgs(p)), Counter(bgs(r))
    ov = sum(min(v, rc.get(k, 0)) for k, v in pc.items())
    if not ov:
        return 0.0
    pr, re_ = ov / (len(p) - 1), ov / (len(r) - 1)
    return 2 * pr * re_ / (pr + re_)


def sents_of(text, lo=40, hi=1200):
    raw = re.sub(r"\s+", " ", str(text))
    return [s.strip() for s in SENT_SPLIT.split(raw) if lo <= len(s.strip()) <= hi]


def prep(doc_text):
    S = sents_of(doc_text)
    doc = Counter(bgs(toks(doc_text)))
    tot = sum(doc.values()) or 1
    return S, [Counter(bgs(toks(s))) for s in S], doc, tot


def pick(S, SB, doc, tot, target, pos_w, lead_only=False, lead_frac=0.0):
    n = len(S)
    limit = int(n * lead_frac) if lead_only else n
    chosen, cov, used, cur = [], Counter(), set(), 0
    while cur < target:
        best, bs = -1, -1e9
        for i in range(limit):
            if i in used:
                continue
            g = sum(c for b, c in SB[i].items() if not cov.get(b)) / tot
            pos = 1.0 - (i / max(1, n - 1))
            sc = g + pos_w * pos / max(1, len(SB[i]))
            if sc > bs:
                best, bs = i, sc
        if best < 0:
            break
        used.add(best)
        chosen.append((best, S[best]))
        for b, c in SB[best].items():
            cov[b] += c
        cur += len(S[best])
    chosen.sort()
    return " ".join(s for _, s in chosen)


def lead_baseline(S, target):
    out, cur = [], 0
    for s in S:
        if cur >= target:
            break
        out.append(s)
        cur += len(s)
    return " ".join(out)


def main():
    tr = pd.read_csv(ROOT / "data/docs297/train.csv")
    rng = np.random.RandomState(0)
    idx = rng.choice(len(tr), size=120, replace=False)
    docs = []
    for i in idx:
        S, SB, doc, tot = prep(tr.at[i, "text"])
        docs.append((S, SB, doc, tot, str(tr.at[i, "summary"])))
    print(f"prepped {len(docs)} docs", flush=True)

    def ev(fn, label):
        sc = [r2(fn(S, SB, doc, tot), ref) for S, SB, doc, tot, ref in docs]
        print(f"{label:46s} ROUGE-2 F1 = {np.mean(sc):.5f}", flush=True)
        return np.mean(sc)

    ev(lambda S, SB, d, t: lead_baseline(S, 1200), "lead-1200")
    ev(lambda S, SB, d, t: lead_baseline(S, 1500), "lead-1500")
    for target in (800, 1000, 1200, 1400, 1800):
        for pw in (0.0, 0.25, 0.5):
            ev(lambda S, SB, d, t, tg=target, p=pw: pick(S, SB, d, t, tg, p),
               f"greedy t={target} pos_w={pw}")
    for frac in (0.3, 0.5):
        ev(lambda S, SB, d, t, f=frac: pick(S, SB, d, t, 1300, 0.25, True, f),
           f"greedy t=1300 lead_only={frac}")
    ev(lambda S, SB, d, t: pick(S, SB, d, t, 1300, 0.25) + " " + lead_baseline(S, 200),
       "greedy t=1300 + lead-200")


if __name__ == "__main__":
    sys.exit(main())
