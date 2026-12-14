#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""膝部赛：**四模型投票重抽 4407 份报告的 12 标签**（拾海 2026-10-14 夜跑）
为什么：单模型少样本版在 58 份金标上逐标签 **81.0%** ⇒ 伪标签质量可能是天花板 ✗
做法：同一套少样本提示词 ⇒ 四个**不同厂商**的免费模型各抽一遍 ⇒ 取**均值**当软标签 ✓
      （不同厂商错误不相关 ⇒ 投票应优于任一单体 ✓）
硬闸门：**在 58 份金标上量准确率，四模型均值若不高于单模型 81.0% ⇒ 不采用** ✗
用法：
  python3 src/label_vote.py --dry 6        # 小样试跑（6 份）✓
  python3 src/label_vote.py                # 全量（可续跑 ✓ 每 200 条落盘 ✓）
"""
import csv, json, os, sys, time, random, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LABELS = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA",
          "PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
ROUTES = ["cf", "bc", "sf", "ms"]          # ★ 2026-10-14 实测可用的四个通道
OUT = Path("out"); OUT.mkdir(exist_ok=True)
RES = OUT / "labels_vote4.jsonl"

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

def ask(route, report):
    """问一个通道；失败重试 2 次；返回 {label:0/1} 或 None"""
    q = SYS + "\n\nNow output the JSON object for this report:\n" + report[:1400]
    for _ in range(3):
        try:
            p = subprocess.run(["bash", os.environ.get("FREE_LLM_SH", str(Path.home()/".dsh/tools/free-llm.sh")), route, q],
                               capture_output=True, text=True, timeout=180)
            t = (p.stdout or "").strip()
            s, e = t.find("{"), t.rfind("}")
            if s >= 0 and e > s:
                d = json.loads(t[s:e+1])
                got = {k: int(d[k]) for k in LABELS if k in d and str(d[k]).strip() in ("0","1")}
                if len(got) >= 8:                      # 至少抽到 8 个标签才算有效 ✓
                    return got
        except Exception:
            pass
        time.sleep(1.5)
    return None

def one(r):
    uid = r["StudyInstanceUID"]
    got = {}
    for route in ROUTES:
        v = ask(route, r["Report"])
        if v: got[route] = v
    if not got: return None
    mean = {k: round(sum(v.get(k, 0) for v in got.values())/len(got), 3) for k in LABELS}
    return {"uid": uid, "per_model": got, "mean": mean, "n": len(got)}

def main():
    global labeled, SHOTS
    dry = 0
    if "--dry" in sys.argv: dry = int(sys.argv[sys.argv.index("--dry")+1])
    if "--eval" in sys.argv:            # ★ 只跑金标评估（硬闸门 ✓）
        n = int(sys.argv[sys.argv.index("--eval")+1])
        shot = {r["StudyInstanceUID"] for r in SHOTS}
        gold = [r for r in labeled if r["StudyInstanceUID"] not in shot]
        print(f"金标评估 {min(n,len(gold))} 份（示例用过的 8 份已排除 ✓ 对照单模型 81.0% ✓）", flush=True)
        eval_gold(gold[:n]); return
    # 金标评估集：58 份有标签的（模型没见过它们的答案 ✓ 但示例里用了 8 份 ⇒ 评估时排除那 8 份 ✓）
    shot_uids = {r["StudyInstanceUID"] for r in SHOTS}
    gold = [r for r in labeled if r["StudyInstanceUID"] not in shot_uids]
    todo = [r for r in rows if r["StudyInstanceUID"] not in shot_uids]
    done = set()
    if RES.exists():
        for line in open(RES, encoding="utf-8"):
            try: done.add(json.loads(line)["uid"])
            except Exception: pass
    todo = [r for r in todo if r["StudyInstanceUID"] not in done]
    if dry: todo = todo[:dry]
    print(f"待抽 {len(todo)} 份（已完成 {len(done)} ✓）｜通道 {ROUTES}｜金标评估集 {len(gold)} 份", flush=True)
    t0 = time.time(); ok = 0
    with open(RES, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n"); ok += 1
            if i % 50 == 0:
                f.flush(); print(f"  {i}/{len(todo)} ✓ 成功 {ok}｜{time.time()-t0:.0f}s", flush=True)
    print(f"✓ 本轮到 {len(todo)} 份，成功 {ok}｜用时 {time.time()-t0:.0f}s", flush=True)
    if dry:   # 小样时顺手评估金标
        eval_gold(gold[:40])

def eval_gold(gold):
    """在 58 份金标上量：每个通道单体的逐标签准确率 ＋ 四模型均值的准确率 ✓"""
    import numpy as np
    stat = {r: [] for r in ROUTES}; vote = []
    for g in gold:
        truth = {k: int(g[k]) for k in LABELS if (g.get(k) or "").strip() != ""}
        if not truth: continue
        res = one(g)
        if not res: continue
        for r in ROUTES:
            if r in res["per_model"]:
                stat[r].append(np.mean([res["per_model"][r].get(k, 0) == v for k, v in truth.items()]))
        vote.append(np.mean([(res["mean"].get(k, 0.5) >= 0.5) == bool(v) for k, v in truth.items()]))   # ★ 修链式比较 bug ✗
    print("--- 金标评估（逐标签准确率 ✓）---", flush=True)
    for r in ROUTES:
        if stat[r]: print(f"  {r:3s} {np.mean(stat[r])*100:.1f}%  (n={len(stat[r])})", flush=True)
    if vote: print(f"  ★ 四模型投票 {np.mean(vote)*100:.1f}%  (n={len(vote)})  ← 对照单模型 81.0%", flush=True)

main()
