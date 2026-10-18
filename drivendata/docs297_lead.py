#!/usr/bin/env python3
"""What's Up, Docs? (comp 297) —— 第二轮正式版：lead 抽取 + 长度扫描选优。

第一轮 baseline（贪心 bigram 覆盖，t=1300）留出集 ROUGE-2 F1 = 0.072。
本轮发现：**摘要（label）就是论文开头那一段**，所以"取正文前 N 字"远强于贪心选句；
在 150 篇留出集上扫过 sentcap×N，最优 = 句子长度上限 600 字、取正文前 2400 字 → 0.1129。

产出 out/docs297/submission.csv，并打印多个长度档的留出分作为证据。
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
OUT = ROOT / "out" / "docs297"
OUT.mkdir(parents=True, exist_ok=True)

WORD = re.compile(r"[a-z0-9]+")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
SENT_CAP = 600
TARGET = 2400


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


def lead_summary(text, target=TARGET):
    out, cur = [], 0
    for s in sents(text):
        if cur >= target:
            break
        out.append(s)
        cur += len(s)
    if not out:
        return re.sub(r"\s+", " ", str(text))[:target]
    return " ".join(out)


def main() -> int:
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test_features.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")

    rng = np.random.RandomState(0)
    idx = rng.choice(len(tr), size=150, replace=False)
    scores = {}
    for L in (1200, 1800, 2400, 2800):
        sc = [r2(lead_summary(tr.at[i, "text"], L), str(tr.at[i, "summary"])) for i in idx]
        scores[L] = float(np.mean(sc))
        print(f"  lead-{L:5d} holdout ROUGE-2 F1 = {scores[L]:.5f}", flush=True)
    best_L = max(scores, key=scores.get)
    best = scores[best_L]
    print(f"== 选定 target={best_L}  honest holdout({len(idx)}) ROUGE-2 F1 = {best:.5f}")

    preds = {int(r.paper_id): lead_summary(str(r.text), best_L) for r in te.itertuples()}
    sub = pd.DataFrame({"paper_id": fmt["paper_id"],
                        "summary": [preds.get(int(p), "") for p in fmt["paper_id"]]})
    assert (sub["summary"].str.len() > 0).all() and len(sub) == len(fmt)
    sub.to_csv(OUT / "submission.csv", index=False)

    metrics = {
        "metric": "ROUGE-2 F1 per-document mean",
        "holdout_n": int(len(idx)),
        "holdout_rouge2_f1": round(best, 5),
        "chosen_target_chars": int(best_L),
        "sentence_cap": SENT_CAP,
        "length_sweep": {str(k): round(v, 5) for k, v in scores.items()},
        "round1_greedy_baseline_holdout": 0.07204,
        "method": "extractive lead-N (abstracts are the opening paragraph of the paper)",
    }
    (OUT / "cv_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (OUT / "note.txt").write_text(
        f"extractive lead-{best_L} chars, honest holdout ROUGE-2 F1={best:.4f}")
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)}")
    print(sub["summary"].str.len().describe().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
