#!/usr/bin/env python3
"""膝部赛：**少样本版** LLM 抽标签（用 8 份金标做示例）—— 目标把 75.7% 抬到 85%+
"""
import csv, json, os, time, subprocess, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LABELS = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA",
          "PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
def fmt(r):
    lab = {k: int(r[k]) for k in LABELS if (r.get(k) or "").strip() != ""}
    return f"REPORT:\n{r['Report'][:1500]}\nJSON: {json.dumps(lab, ensure_ascii=False)}"
rows = [r for r in csv.DictReader(open("data/train.csv", encoding="utf-8")) if (r.get("ACL") or "").strip() != ""]
random.seed(0); random.shuffle(rows)
shots, test = rows[:8], rows[8:]
SYS = ("You are a radiologist. Read a knee MRI report (any language) and output ONLY a JSON object "
       "mapping each of these 12 findings to 0 (absent) or 1 (present): " + ", ".join(LABELS) + ".\n"
       "Examples:\n" + "\n".join(fmt(r) for r in shots))
def ask(report):
    for i in range(3):
        try:
            r = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")), ["sf","th","zp"][min(i,2)],
                                SYS + "\n\nNow:\nREPORT:\n" + report[:3000] + "\nJSON:"],
                               capture_output=True, text=True, timeout=180)
            t = (r.stdout or "").strip(); s, e = t.find("{"), t.rfind("}")
            if s >= 0 and e > s:
                d = json.loads(t[s:e+1]); return {k: int(v) for k, v in d.items() if k in LABELS}
        except Exception: pass
        time.sleep(1+i)
    return {}
t0=time.time()
with ThreadPoolExecutor(max_workers=6) as pool:
    preds = list(pool.map(lambda r: (r["StudyInstanceUID"], ask(r["Report"])), test))
print(f"  测试样本 {len(test)} 份（示例 {len(shots)} 份）｜用时 {(time.time()-t0)/60:.1f} 分", flush=True)
tot=cor=0; per={k:[0,0] for k in LABELS}
for (u,p), r in zip(preds, test):
    for k in LABELS:
        if k in p:
            tot+=1; cor += (p[k]==int(r[k])); per[k][0]+= (p[k]==int(r[k])); per[k][1]+=1
print(f"  ★ 少样本逐标签准确率: {cor}/{tot} = {cor/max(tot,1)*100:.1f}%（零样本是 75.7%）")
for k in LABELS:
    c,n = per[k]
    if n: print(f"    {k:20s} {c}/{n} = {c/n*100:.0f}%")
json.dump([{"uid":u,"pred":p} for u,p in preds], open("out/llm_label_v2.json","w"), ensure_ascii=False)
