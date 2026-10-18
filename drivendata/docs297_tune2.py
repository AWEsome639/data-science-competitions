#!/usr/bin/env python3
"""297 —— 第二轮：围绕"lead 基线最强"这个发现做长度/组合扫描。"""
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


def lead(S, target):
    out, cur = [], 0
    for s in S:
        if cur >= target:
            break
        out.append(s)
        cur += len(s)
    return " ".join(out)


def lead_plus_greedy(S, SB, doc, tot, lead_len, extra, pos_w=0.0):
    """前 lead_len 字的 lead 段 + 用 bigram 覆盖增益补 extra 字（跳过已选句）。"""
    base = lead(S, lead_len)
    used = set()
    cur = 0
    for i, s in enumerate(S):
        if base.find(s) >= 0:
            used.add(i)
            cur += len(s)
        if cur >= lead_len:
            break
    chosen, cov, add = [], Counter(), 0
    for s in S:
        pass
    cov = Counter(bgs(toks(base)))
    while add < extra:
        best, bs = -1, -1e9
        for i in range(len(S)):
            if i in used:
                continue
            g = sum(c for b, c in SB[i].items() if not cov.get(b)) / tot
            sc = g + pos_w * (1.0 - i / max(1, len(S) - 1)) / max(1, len(SB[i]))
            if sc > bs:
                best, bs = i, sc
        if best < 0:
            break
        used.add(best)
        chosen.append((best, S[best]))
        for b, c in SB[best].items():
            cov[b] += c
        add += len(S[best])
    chosen.sort()
    return base + " " + " ".join(s for _, s in chosen)


def main():
    tr = pd.read_csv(ROOT / "data/docs297/train.csv")
    rng = np.random.RandomState(0)
    idx = rng.choice(len(tr), size=150, replace=False)
    docs = []
    for i in idx:
        S = sents_of(tr.at[i, "text"])
        doc = Counter(bgs(toks(tr.at[i, "text"])))
        docs.append((S, [Counter(bgs(toks(s))) for s in S], doc,
                     sum(doc.values()) or 1, str(tr.at[i, "summary"])))
    print(f"prepped {len(docs)} docs", flush=True)

    def ev(fn, label):
        sc = [r2(fn(S, SB, d, t), ref) for S, SB, d, t, ref in docs]
        m = float(np.mean(sc))
        print(f"{label:38s} ROUGE-2 F1 = {m:.5f}", flush=True)
        return m

    for L in (1200, 1500, 1800, 2100, 2500, 3000, 4000):
        ev(lambda S, SB, d, t, x=L: lead(S, x), f"lead-{L}")
    for lead_len, extra in ((1200, 300), (1500, 300), (1200, 600), (1800, 400),
                            (1500, 800), (2000, 500)):
        ev(lambda S, SB, d, t, a=lead_len, b=extra: lead_plus_greedy(S, SB, d, t, a, b),
           f"lead-{lead_len}+greedy-{extra}")


if __name__ == "__main__":
    sys.exit(main())
