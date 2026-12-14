#!/usr/bin/env python3
"""膝部赛：**给全部 4407 份报告抽 12 标签**（少样本版，实测 81.0%）—— 拾海 2026-10-10 21:3x
产出 out/pseudo_labels.jsonl（{uid, pred:{12 标签}}）；每 200 条落一个分片 ⇒ 可续跑。
"""
import csv, json, os, time, subprocess, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LABELS = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA",
          "PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
OUT = Path("out"); (OUT/"shards").mkdir(parents=True, exist_ok=True)
def fmt(r):
    lab = {k: int(r[k]) for k in LABELS if (r.get(k) or "").strip() != ""}
    return f"REPORT:\n{r['Report'][:1200]}\nJSON: {json.dumps(lab, ensure_ascii=False)}"
rows = list(csv.DictReader(open("data/train.csv", encoding="utf-8")))
labeled = [r for r in rows if (r.get("ACL") or "").strip() != ""]
random.seed(0); random.shuffle(labeled)
SHOTS = labeled[:8]
SYS = ("You are a radiologist. Read a knee MRI report (any language) and output ONLY a JSON object "
       "mapping each of these 12 findings to 0 (absent) or 1 (present): " + ", ".join(LABELS) + ".\n"
       "Examples:\n" + "\n".join(fmt(r) for r in SHOTS))
def ask(report):
    for i in range(3):
        try:
            r = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")), ["sf","ms","km","th","zp"][min(i,4)],
                                SYS + "\n\nNow:\nREPORT:\n" + report[:2500] + "\nJSON:"],
                               capture_output=True, text=True, timeout=180)
            t = (r.stdout or "").strip(); s, e = t.find("{"), t.rfind("}")
            if s >= 0 and e > s:
                d = json.loads(t[s:e+1])
                p = {k: int(v) for k, v in d.items() if k in LABELS}
                if len(p) >= 10: return p
        except Exception: pass
        time.sleep(1+i)
    return {}
SH = 200
for i in range(0, len(rows), SH):
    part = OUT/"shards"/f"{i//SH:03d}.jsonl"
    chunk = rows[i:i+SH]
    # ★ 追加式：先读已完成的 uid，只补缺的（2026-10-10 修：原来用 "w" 覆盖 ⇒ 补跑会丢已抽的）
    done = set()
    if part.exists():
        for l in part.open(encoding="utf-8"):
            if l.strip():
                try: done.add(json.loads(l)["uid"])
                except Exception: pass
    todo = [r for r in chunk if r["StudyInstanceUID"] not in done]
    if not todo:
        continue
    print(f"  [{time.strftime('%H:%M')}] 片 {i//SH}: 补 {len(todo)} 条（已有 {len(done)}）", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool, part.open("a", encoding="utf-8") as fh:
        for r, p in zip(todo, pool.map(lambda r: ask(r["Report"]), todo)):
            if p:
                fh.write(json.dumps({"uid": r["StudyInstanceUID"], "pred": p,
                                     "gold": {k: r[k] for k in LABELS if (r.get(k) or "").strip() != ""}},
                                    ensure_ascii=False)+"\n")
print("★ 完成（本轮）", flush=True)
