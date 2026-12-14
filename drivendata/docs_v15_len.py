#!/usr/bin/env python3
"""docs297 v15：**长度定向**的 LLM 摘要（拾海 2026-10-08 夜）—— 数据驱动
实测：参考摘要中位 **1258 字符 / 182 词**（10–90 分位 790–1764）；
      而我 v12a 只有 679（太短）、v13/v14 有 1900+（太长）⇒ 只有抽取版长度贴合。
做法：① 两种"180 词"提示各生成一份；② 逐篇**挑长度最接近 1258 字符**的那份；
      ③ 再按字符预算 790–1764 做**尾部截断/补抽取**，把长度压进参考分布内。
"""
import sys, os, subprocess, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import docs_v3 as v3, docs_v8 as v8
D = ROOT/"data"/"docs297"; tr = pd.read_csv(D/"train.csv"); te = pd.read_csv(D/"test_features.csv")
OUT = ROOT/"out"/"docs_v15"; OUT.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("DOCS_LIMIT", "0")) or len(te)
TARGET, LO, HI = 1258, 790, 1764
score = v3.fit_nb(tr["text"].tolist(), tr["summary"].tolist(), alpha=0.08, max_sent=45)
def extract(text, budget=1100):
    s0, s1 = v8.block_span(str(text)); raw = v3.re.sub(r"\s+", " ", str(text)[s0:s1])
    ss = [s.strip() for s in v3.SPLIT.split(raw) if 20 <= len(s.strip()) <= 600][:200]
    sc = [(float(np.mean([score.get(b, -3.0) for b in v3.bgs(v3.toks(s))])), j, s) for j, s in enumerate(ss) if v3.bgs(v3.toks(s))]
    sc.sort(key=lambda x: -x[0]); out, cur = [], 0
    for _v, _j, s in sc:
        if cur >= budget: break
        out.append(s); cur += len(s)
    return " ".join(out)
P1 = ("Write a 180-word abstract of the following research paper excerpts. Reuse the paper's own wording and "
      "terminology as much as possible. Cover the research question, data, method and main findings. "
      "Output only the abstract.\n\nEXCERPTS:\n")
P2 = ("Summarize the following research paper excerpts as a single dense paragraph of about 180 words, keeping the "
      "paper's own phrasing and all specific numbers and method names. Output only the abstract.\n\nEXCERPTS:\n")
def ask(p):
    try:
        r = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")), "sf", p], capture_output=True, text=True, timeout=180)
        t = (r.stdout or "").strip()
        return t if len(t) > 60 and not t.startswith("❌") else ""
    except Exception:
        return ""
def fit_len(txt, ex):
    """把长度压进参考分布：太长截到句末、太短补抽取原文"""
    t = txt.strip()
    if len(t) > HI:                                   # 截到 HI 附近的句末
        cut = t[:HI]; p = max(cut.rfind('. '), cut.rfind('.\n'))
        t = cut[:p+1] if p > LO else cut
    if len(t) < LO:                                   # 补抽取（按句补，直到进区间）
        for s in ex.split('. '):
            if len(t) >= TARGET: break
            t = (t + ' ' + s.strip().rstrip('.')).strip() + '.'
    return t
def work(i):
    ex = extract(te["text"].iloc[i]); c = [x for x in (ask(P1 + ex), ask(P2 + ex)) if x]
    return i, ex, c
t0 = time.time(); res = {}
with ThreadPoolExecutor(max_workers=6) as pool:
    for n, (i, ex, c) in enumerate(pool.map(work, range(LIMIT)), 1):
        res[i] = (ex, c)
        if n % 50 == 0: print(f"  {n}/{LIMIT}｜{(time.time()-t0)/60:.1f} 分｜有候选 {sum(1 for _e,cc in res.values() if cc)}", flush=True)
picked = []
for i in range(LIMIT):
    ex, c = res[i]
    if not c: picked.append(fit_len(ex, ex)); continue
    best = min(c, key=lambda t: abs(len(t) - TARGET))       # 挑最接近 1258 字符的
    picked.append(fit_len(best, ex))
lengths = [len(x) for x in picked]
d = pd.DataFrame({"paper_id": te["paper_id"][:LIMIT], "summary": picked})
d.to_csv(OUT/"submission.csv", index=False)
json.dump({"median_len": int(np.median(lengths)), "target": TARGET, "n": LIMIT, "llm_ok": sum(1 for _e,c in res.values() if c)}, open(OUT/"meta.json","w"), indent=1)
print(f"  ★ 完成：中位长度 {int(np.median(lengths))} 字符（目标 {TARGET}）｜有 LLM 候选 {sum(1 for _e,c in res.values() if c)}/{LIMIT}｜用时 {(time.time()-t0)/60:.1f} 分", flush=True)
