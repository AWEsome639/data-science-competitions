#!/usr/bin/env python3
"""docs297 v12：**用免费 LLM 做摘要**（这赛本来就是"LLM 摘要"赛，我们一直在做抽取式）—— 拾海 2026-10-07 夜
做法：先用 NB（alpha0.08、块内、budget1100）选出关键句 ⇒ 交给免费模型（siliconflow Qwen2.5-7B）
      改写成 ~100 词摘要 ⇒ 两个变体：
        v12a 纯 LLM 改写
        v12b LLM 改写 ＋ 抽取原文拼接（ROUGE-2 看二元组重叠，拼接能保住字面重叠）
免费通道：`bash ~/.dsh/tools/free-llm.sh sf "<提示>"`（子进程调用 ⇒ 不碰密钥）
"""
import sys, os, subprocess, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import docs_v3 as v3, docs_v8 as v8
D = ROOT/"data"/"docs297"; tr = pd.read_csv(D/"train.csv"); te = pd.read_csv(D/"test_features.csv")
OUT = ROOT/"out"/"docs_v12"; OUT.mkdir(parents=True, exist_ok=True)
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
PROMPT = ("Rewrite the following excerpts from a research paper into ONE fluent, information-dense abstract "
          "of about 100 words. Keep the key technical terms and findings. Output only the abstract.\n\nEXCERPTS:\n")
# ★ v12c：**面向 ROUGE 的提示** —— 要求尽量沿用原文措辞（ROUGE-2 比的是二元组重叠，改写得越"自由"越吃亏）
import os as _os
if _os.environ.get("ROUGE_PROMPT"):
    PROMPT = ("Write a ~100-word abstract of the following research paper excerpts. "
              "IMPORTANT: reuse the paper's own wording and phrasing as much as possible (do not paraphrase freely), "
              "keep the key technical terms, methods and findings, and write it as one fluent paragraph. "
              "Output only the abstract.\n\nEXCERPTS:\n")
    OUT = ROOT/"out"/"docs_v12c"; OUT.mkdir(parents=True, exist_ok=True)
def ask(excerpt):
    try:
        r = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")), "sf", PROMPT + excerpt],
                           capture_output=True, text=True, timeout=180)
        t = (r.stdout or "").strip()
        return t if len(t) > 40 and "❌" not in t[:3] else ""
    except Exception:
        return ""
import os
LIMIT = int(os.environ.get("DOCS_LIMIT", "0")) or len(te)
def work(i):
    txt = te["text"].iloc[i]; ex = extract(txt)
    llm = ask(ex)
    return i, ex, llm
t0 = time.time(); res = {}
with ThreadPoolExecutor(max_workers=6) as pool:
    for n, (i, ex, llm) in enumerate(pool.map(work, range(LIMIT)), 1):
        res[i] = (ex, llm)
        if n % 25 == 0: print(f"  {n}/{len(te)}｜已用 {(time.time()-t0)/60:.1f} 分｜LLM 成功 {sum(1 for _e,l in res.values() if l)}", flush=True)
ok = sum(1 for _e, l in res.values() if l)
print(f"  LLM 成功 {ok}/{len(te)}｜用时 {(time.time()-t0)/60:.1f} 分", flush=True)
a = [res[i][1] or res[i][0] for i in range(LIMIT)]                    # 纯 LLM（失败回退抽取）
b = [(res[i][1] + " " + res[i][0]).strip() if res[i][1] else res[i][0] for i in range(LIMIT)]
for tag, col in (("a", a), ("b", b)):
    d = pd.DataFrame({"paper_id": te["paper_id"][:LIMIT], "summary": col})
    d.to_csv(OUT/f"submission_{tag}.csv", index=False)
    print(f"  → submission_{tag}.csv（平均 {d['summary'].str.len().mean():.0f} 字符）", flush=True)
json.dump({"llm_ok": ok, "n": len(te)}, open(OUT/"meta.json", "w"), indent=1)
