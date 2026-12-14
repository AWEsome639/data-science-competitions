#!/usr/bin/env python3
"""膝部赛：**用免费 LLM 从放射科报告抽 12 个标签**，在 58 份金标上验证（拾海 2026-10-10 07:2x）
若准确率高 ⇒ 可给其余 4349 份报告造伪标签 ⇒ 训影像模型（Kaggle 免费 GPU）。
"""
import csv, json, os, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LABELS = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA",
          "PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
SYS = ("You are a radiologist. Given a knee MRI report (any language), decide for each of these 12 findings "
       "whether it is PRESENT (1) or ABSENT (0): " + ", ".join(LABELS) + ".\n"
       "Answer with ONLY a JSON object mapping each finding name to 0 or 1, no other text.")
def ask(report):
    for i in range(3):
        try:
            r = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")),
                                ["sf","th","zp"][min(i,2)], SYS + "\n\nREPORT:\n" + report[:3000]],
                               capture_output=True, text=True, timeout=180)
            t = (r.stdout or "").strip()
            s, e = t.find("{"), t.rfind("}")
            if s >= 0 and e > s:
                d = json.loads(t[s:e+1])
                return {k: int(v) for k, v in d.items() if k in LABELS}
        except Exception:
            pass
        time.sleep(1+i)
    return {}
rows = [r for r in csv.DictReader(open("data/train.csv", encoding="utf-8"))
        if (r.get("ACL") or "").strip() != ""]
print(f"  金标样本 {len(rows)} 份", flush=True)
t0 = time.time()
with ThreadPoolExecutor(max_workers=6) as pool:
    preds = list(pool.map(lambda r: (r["StudyInstanceUID"], ask(r["Report"])), rows))
print(f"  预测完成，用时 {(time.time()-t0)/60:.1f} 分", flush=True)
json.dump([{"uid": u, "pred": p} for u, p in preds], open("out/llm_label_probe.json","w"), ensure_ascii=False)
# 评估
tot = cor = 0; per = {k: [0,0] for k in LABELS}
for (u, p), r in zip(preds, rows):
    for k in LABELS:
        gold = int(r[k]); 
        if k in p:
            tot += 1; cor += (p[k] == gold); per[k][1] += 1; per[k][0] += (p[k] == gold)
print(f"  ★ 逐标签准确率: {cor}/{tot} = {cor/max(tot,1)*100:.1f}%")
for k in LABELS:
    c, n = per[k]
    print(f"    {k:20s} {c}/{n}" + (f" = {c/n*100:.0f}%" if n else " （无预测）"))
