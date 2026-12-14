#!/usr/bin/env python3
"""测：**一次调用抽 5 份报告**的准确率与速度（对比单份 81.0%）"""
import csv, json, os, time, subprocess, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LABELS = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA",
          "PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
def fmt(r, tag):
    lab = {k:int(r[k]) for k in LABELS if (r.get(k) or "").strip()!=""}
    return f"{tag}: REPORT: {r['Report'][:700]}\n{tag}: JSON: {json.dumps(lab, ensure_ascii=False)}"
rows=[r for r in csv.DictReader(open("data/train.csv",encoding="utf-8")) if (r.get("ACL") or "").strip()!=""]
random.seed(1); random.shuffle(rows)
shots, rest = rows[:4], rows[4:]
SYS=("You are a radiologist. Read each knee MRI report and output ONLY a JSON array, one object per report "
     "in the SAME order, each mapping these 12 findings to 0/1: "+", ".join(LABELS)+".\nExamples:\n"
     + "\n".join(fmt(r,f"EX{i+1}") for i,r in enumerate(shots)))
B=5
groups=[rest[i:i+B] for i in range(0, min(len(rest), 100), B)]
def ask(g):
    body="\n\n".join(f"REPORT {j+1}:\n{r['Report'][:900]}" for j,r in enumerate(g))
    for i in range(3):
        try:
            r=subprocess.run(["bash",os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")),["sf","th","zp"][min(i,2)],
                              SYS+"\n\nNow, output a JSON array of "+str(len(g))+" objects:\n"+body],
                             capture_output=True,text=True,timeout=240)
            t=(r.stdout or "").strip(); s,e=t.find("["),t.rfind("]")
            if s>=0 and e>s:
                arr=json.loads(t[s:e+1])
                if isinstance(arr,list) and len(arr)==len(g):
                    return [{k:int(v) for k,v in o.items() if k in LABELS} for o in arr]
        except Exception: pass
        time.sleep(1+i)
    return [{} for _ in g]
t0=time.time()
with ThreadPoolExecutor(max_workers=6) as pool: out=list(pool.map(ask, groups))
tot=cor=0
for g,preds in zip(groups,out):
    for r,p in zip(g,preds):
        for k in LABELS:
            if k in p: tot+=1; cor += (p[k]==int(r[k]))
print(f"  批量({B}份/次)：{len(groups)} 次调用、{sum(len(g) for g in groups)} 份、用时 {(time.time()-t0)/60:.1f} 分")
print(f"  ★ 逐标签准确率 {cor}/{tot} = {cor/max(tot,1)*100:.1f}%（单份版 81.0%）")
