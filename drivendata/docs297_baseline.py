#!/usr/bin/env python3
"""What's Up, Docs? (comp 297) —— 抽取式 baseline。

指标 = 每篇文档的 ROUGE-2 F1 的算术平均（越小/越大见赛题页）。
本机没有 nltk / rouge_score / transformers（实测），所以 ROUGE-2 自己实现：
小写化 + 只留字母数字的词 + 空格 join（与 rouge_score 默认口径一致）。

方法（无 LLM、纯 CPU）：
  1. 把论文正文切成句子；
  2. 句子里挑"与全文 bigram 覆盖率最高"的一组，贪心加进去直到长度 ≈ 目标字符数；
  3. 位置先验（摘要通常在前半部分）给一点加成。

产出：
  out/docs297/submission.csv
  out/docs297/cv_metrics.json   —— 在 train 自留集上的 ROUGE-2 F1（诚实估计）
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
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def norm(text: str) -> str:
    """rouge_score 默认口径：小写 + 非字母数字转空格。"""
    return " ".join(WORD.findall(str(text).lower()))


def bigrams(tokens):
    return list(zip(tokens, tokens[1:]))


def rouge2_f1(pred: str, ref: str) -> float:
    p, r = norm(pred).split(), norm(ref).split()
    if len(p) < 2 or len(r) < 2:
        return 0.0
    pc, rc = Counter(bigrams(p)), Counter(bigrams(r))
    overlap = sum(min(v, rc.get(k, 0)) for k, v in pc.items())
    if overlap == 0:
        return 0.0
    prec = overlap / max(1, len(p) - 1)
    rec = overlap / max(1, len(r) - 1)
    return 2 * prec * rec / (prec + rec)


def sentences(text: str, min_len=40, max_len=1200):
    """切句并过滤太短/太长的碎块（Markdown 标题、公式块等）。"""
    raw = re.sub(r"\s+", " ", str(text))
    out = []
    for s in SENT_SPLIT.split(raw):
        s = s.strip()
        if min_len <= len(s) <= max_len:
            out.append(s)
    return out


def summarize_extractive(text: str, target_len: int = 1300, position_weight: float = 0.25) -> str:
    """贪心选句：分数 = 该句 bigram 对全文 bigram 的覆盖增益 + 位置先验。"""
    sents = sentences(text)
    if not sents:
        return re.sub(r"\s+", " ", str(text))[:target_len]

    doc_bg = Counter(bigrams(norm(text).split()))
    total = sum(doc_bg.values()) or 1
    sent_bg = [Counter(bigrams(norm(s).split())) for s in sents]

    chosen, covered, used = [], Counter(), set()
    cur_len = 0
    n = len(sents)
    while cur_len < target_len:
        best, best_score = -1, -1.0
        for i in range(n):
            if i in used:
                continue
            gain = sum(cnt for bg, cnt in sent_bg[i].items()
                       if not covered.get(bg)) / total
            pos = 1.0 - (i / max(1, n - 1))
            score = gain + position_weight * pos * (1.0 / max(1, len(sent_bg[i]) or 1))
            if score > best_score:
                best, best_score = i, score
        if best < 0:
            break
        used.add(best)
        chosen.append((best, sents[best]))
        for bg, cnt in sent_bg[best].items():
            covered[bg] += cnt
        cur_len += len(sents[best])
    chosen.sort(key=lambda x: x[0])
    return " ".join(s for _, s in chosen)


def main() -> int:
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test_features.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    print(f"train={tr.shape} test={te.shape} fmt={fmt.shape}")

    # ---- 在 train 自留集上评估（诚实：只用留出集的 ROUGE-2） ----
    rng = np.random.RandomState(0)
    hold = rng.choice(len(tr), size=min(60, len(tr)), replace=False)
    scores = []
    for i in hold:
        pred = summarize_extractive(tr.at[i, "text"], target_len=1300)
        scores.append(rouge2_f1(pred, tr.at[i, "summary"]))
    cv = float(np.mean(scores))
    print(f"== holdout({len(hold)}) ROUGE-2 F1 = {cv:.5f}")

    # ---- 生成 test 提交 ----
    preds = {}
    for _, row in te.iterrows():
        preds[int(row["paper_id"])] = summarize_extractive(str(row["text"]), target_len=1300)
    sub = pd.DataFrame({"paper_id": fmt["paper_id"],
                        "summary": [preds.get(int(p), "") for p in fmt["paper_id"]]})
    assert sub["summary"].notna().all() and (sub["summary"].str.len() > 0).all()
    sub.to_csv(OUT / "submission.csv", index=False)
    (OUT / "cv_metrics.json").write_text(json.dumps({
        "metric": "ROUGE-2 F1 per-document mean",
        "holdout_n": len(hold),
        "holdout_rouge2_f1": round(cv, 5),
        "method": "greedy extractive (bigram coverage + position prior), target_len=1300",
    }, indent=2, ensure_ascii=False))
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)}")
    print(sub["summary"].str.len().describe().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
