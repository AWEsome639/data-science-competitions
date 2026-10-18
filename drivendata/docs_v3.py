#!/usr/bin/env python3
"""What's Up, Docs? (297) 第三轮 —— 抽取策略升级：lead-N 之外再试"抽象度打分选句"。

已知（第二轮）：label = 论文**摘要**，而正文从 Introduction 开始（摘要不在正文里，
1000 篇里只有 16 篇摘要前 200 字能在正文中逐字找到）⇒ 这是"生成摘要"而非"抽取摘要"。
lead-2400 在 150 篇留出集上 ROUGE-2 F1=0.1129，是当时的峰值。

本轮做**同口径全量 5 折**比较（1000 篇，之前只有 150 篇、噪声大）：
  L    lead-N（原方法，N 细扫）
  LT   lead-N + 标题
  LC   lead-N + 去掉引用括号
  NB   朴素贝叶斯式"摘要度"打分选句（bigram 在摘要/正文中的对数比，折内拟合）
  HY   前 1000 字 lead + NB 从前 6000 字里补选到预算 B
只有明确超过 lead 的版本才用于提交。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "docs297"
OUT = ROOT / "out" / "docs_v3"
OUT.mkdir(parents=True, exist_ok=True)
WORD = re.compile(r"[a-z0-9]+")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
CITE = re.compile(r"\([^()]{0,80}?(19|20)\d{2}[a-z]?[^()]{0,40}?\)|\[\d{1,3}\]")
TITLE = re.compile(r"^#+\s*(.+)$", re.M)
SENT_CAP = 600
CUE = ["in this", "this paper", "this article", "this study", "we ", "our ", "i ", "we find",
       "we show", "we examine", "we argue", "we propose", "we present", "results", "findings",
       "contribution", "however", "therefore", "conclude", "evidence", "analysis", "data"]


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


def sents(text, lo=40, hi=SENT_CAP):
    raw = re.sub(r"\s+", " ", str(text))
    return [s.strip() for s in SPLIT.split(raw) if lo <= len(s.strip()) <= hi]


def lead_summary(text, target):
    out, cur = [], 0
    for s in sents(text):
        if cur >= target:
            break
        out.append(s)
        cur += len(s)
    return " ".join(out) if out else re.sub(r"\s+", " ", str(text))[:target]


def title_of(text):
    m = TITLE.search(str(text))
    return m.group(1).strip() if m else ""


# ---------------- NB 式"摘要度"打分 ----------------
def fit_nb(texts, summaries, alpha=0.5, max_sent=45):
    in_sum, in_txt = Counter(), Counter()
    for t, s in zip(texts, summaries):
        sb = set(bgs(toks(s)))
        tb = set()
        for sent in sents(t)[:max_sent]:
            tb.update(bgs(toks(sent)))
        for b in sb:
            in_sum[b] += 1
        for b in tb:
            in_txt[b] += 1
    vocab = set(in_txt)
    score = {b: float(np.log((in_sum.get(b, 0) + alpha) / (in_txt[b] + alpha))) for b in vocab}
    return score


def nb_select(text, score, budget, cand_sent=45, head=0, head_chars=0):
    ss = sents(text)[:cand_sent]
    scored = []
    for i, s in enumerate(ss):
        bs = bgs(toks(s))
        if not bs:
            continue
        val = float(np.mean([score.get(b, -3.0) for b in bs]))
        scored.append((val, i, s))
    scored.sort(key=lambda x: -x[0])
    out, cur = [], 0
    if head:
        out.append(head)
        cur += len(head)
    for val, i, s in scored:
        if cur >= budget:
            break
        out.append(s)
        cur += len(s)
    return " ".join(out)


def main() -> int:
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test_features.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    texts = [str(t) for t in tr["text"]]
    sums = [str(s) for s in tr["summary"]]
    titles = [title_of(t) for t in texts]
    n = len(texts)
    rng = np.random.RandomState(0)
    folds = np.zeros(n, dtype=int)
    for i, idx in enumerate(np.array_split(rng.permutation(n), 5)):
        folds[idx] = i
    print(f"train={n} test={len(te)} folds=5", flush=True)

    results = {}

    # ---- L / LT / LC：固定规则，全量 1000 篇 ----
    for L in (1800, 2000, 2200, 2400, 2600, 2800):
        results[f"L{L}"] = float(np.mean([r2(lead_summary(texts[i], L), sums[i]) for i in range(n)]))
    for name, fn in (("LT2400", lambda i: (titles[i] + ". " if titles[i] else "") + lead_summary(texts[i], 2400)),
                     ("LC2400", lambda i: lead_summary(CITE.sub(" ", texts[i]), 2400)),
                     ("LTC2400", lambda i: (titles[i] + ". " if titles[i] else "")
                      + lead_summary(CITE.sub(" ", texts[i]), 2400))):
        results[name] = float(np.mean([r2(fn(i), sums[i]) for i in range(n)]))
    for k in sorted(results):
        print(f"  {k:8s} ROUGE-2 F1 = {results[k]:.5f}", flush=True)

    # ---- NB / HY：折内拟合，全量 5 折 ----
    for budget in (1600, 2000, 2400):
        sc = np.zeros(n)
        for f in range(5):
            fit_i = np.where(folds != f)[0]
            ev_i = np.where(folds == f)[0]
            score = fit_nb([texts[i] for i in fit_i], [sums[i] for i in fit_i])
            for i in ev_i:
                sc[i] = r2(nb_select(texts[i], score, budget), sums[i])
        results[f"NB{budget}"] = float(sc.mean())
        print(f"  NB{budget:<6d} ROUGE-2 F1 = {sc.mean():.5f}", flush=True)
        for head_chars in (800, 1200):
            sc2 = np.zeros(n)
            for f in range(5):
                fit_i = np.where(folds != f)[0]
                ev_i = np.where(folds == f)[0]
                score = fit_nb([texts[i] for i in fit_i], [sums[i] for i in fit_i])
                for i in ev_i:
                    hd = lead_summary(texts[i], head_chars)
                    sc2[i] = r2(nb_select(texts[i], score, budget, head=hd), sums[i])
            results[f"HY{head_chars}_{budget}"] = float(sc2.mean())
            print(f"  HY{head_chars}_{budget:<5d} ROUGE-2 F1 = {sc2.mean():.5f}", flush=True)

    best = max(results, key=results.get)
    print(f"== 全量 5 折最优 = {best} ({results[best]:.5f})；第二轮 lead-2400 在 150 篇留出上 0.1129、榜分 0.1151", flush=True)

    # ---- 生成提交：最优策略用**全量训练集**拟合后套到 test ----
    score_full = fit_nb(texts, sums)
    ttexts = [str(t) for t in te["text"]]
    if best.startswith("HY"):
        hc, b = best[2:].split("_")
        preds = [nb_select(t, score_full, int(b), head=lead_summary(t, int(hc))) for t in ttexts]
    elif best.startswith("NB"):
        preds = [nb_select(t, score_full, int(best[2:])) for t in ttexts]
    elif best.startswith("LT"):
        preds = [(title_of(t) + ". " if title_of(t) else "") + lead_summary(t, 2400) for t in ttexts]
    elif best.startswith("LC"):
        preds = [lead_summary(CITE.sub(" ", t), 2400) for t in ttexts]
    elif best.startswith("LTC"):
        preds = [(title_of(t) + ". " if title_of(t) else "") + lead_summary(CITE.sub(" ", t), 2400)
                 for t in ttexts]
    else:
        preds = [lead_summary(t, int(best[1:])) for t in ttexts]

    sub = pd.DataFrame({"paper_id": fmt["paper_id"].values,
                        "summary": [preds.get(int(p), "") if isinstance(preds, dict) else preds[
                            list(fmt["paper_id"].values).index(p)] if False else "" for p in fmt["paper_id"]]})
    # 直接按 paper_id 建映射（test 的 paper_id 与 fmt 顺序可能不同）
    m = {int(pid): s for pid, s in zip(te["paper_id"].values, preds)}
    sub["summary"] = [m[int(p)] for p in fmt["paper_id"].values]
    assert sub["summary"].str.len().gt(0).all() and len(sub) == len(fmt)
    sub.to_csv(OUT / "submission.csv", index=False)
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"all_1000_rouge2": {k: round(v, 5) for k, v in results.items()}, "best": best,
         "round2_holdout150_lead2400": 0.1129, "round2_lb": 0.1151}, indent=2, ensure_ascii=False))
    (OUT / "note.txt").write_text(f"v3 {best} full1000 ROUGE2={results[best]:.4f}")
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)} 平均长度={sub['summary'].str.len().mean():.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
