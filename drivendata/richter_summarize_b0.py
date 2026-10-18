#!/usr/bin/env python3
"""Richter B0「归因臂」汇总 —— 把 out/richter_v4/fold2_B0_*.json 合成 summary_B0.json。

B0 = C + B 的静态列（交互/派生/频次/聚类），但 te_multi 只做 GEO（不做交互类 TE）。
⇒ B 与 B0 只差「交互类 TE」这一块，B0 用来归因：
    ① 若 B0 ≈ C/A（random 口径）而 B 明显更差 ⇒ 伤害来自交互类 TE（细粒度键的 TE 自泄漏）；
    ② 若 B0 ≈ B ⇒ 伤害来自多出来的静态列本身。
  group 口径（GroupKFold by geo3）再回答同一块 TE 在「没见过的街区」上是否也伤。

OOF 口径与 richter_summarize.py 一致：OOF = Σ正确数 / Σ样本数（非逐折均值的平均）；
逐折配对差以 A 为基线（random 口径的 A 用上一轮 fold_A_random_*.json，同一套折已六项复核）。
输出：out/richter_v4/summary_B0.json（**不碰** summary_fold2.json）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "richter_v4"
CALIBERS = ["random", "group"]
FOLDS = range(5)


def load_folds(prefix, folds_name):
    """读 fold2_{prefix}_{folds_name}_{0..4}.json；缺折如实记录，不造数。"""
    accs, ns, cors, secs, feats, missing = [], [], [], [], [], []
    for k in FOLDS:
        p = OUT / f"fold2_{prefix}_{folds_name}_{k}.json"
        if not p.exists():
            missing.append(k)
            continue
        d = json.loads(p.read_text())
        accs.append(d["acc"]); ns.append(d["n"]); cors.append(d["n_correct"])
        secs.append(d["sec"]); feats.append(d["features"])
    return {"accs": accs, "ns": ns, "cors": cors, "secs": secs, "feats": feats,
            "missing": missing}


def load_a_random_baseline():
    """上一轮的 A 基线（fold_A_random_*.json，文件名不带 fold2_ 前缀）。"""
    accs, ns, cors = [], [], []
    for k in FOLDS:
        d = json.loads((OUT / f"fold_A_random_{k}.json").read_text())
        accs.append(d["acc"]); ns.append(d["n"]); cors.append(d["n_correct"])
    return {"accs": accs, "ns": ns, "cors": cors}


def paired(a, b):
    """逐折配对差（a−b）：均值 ± 配对 SE，t(df=4)，|t|≥2 视为显著。"""
    d = np.array(a["accs"], dtype=float) - np.array(b["accs"], dtype=float)
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    t = float(d.mean() / se) if se else 0.0
    return {"mean": round(float(d.mean()), 5), "se": round(se, 5), "t": round(t, 2),
            "foldwise": [round(float(x), 5) for x in d],
            "significant": bool(abs(t) >= 2)}


def block(d):
    if d["missing"]:
        return {"missing_folds": d["missing"], "partial_folds": d["accs"]}
    return {"acc": round(sum(d["cors"]) / sum(d["ns"]), 5),
            "mean_of_folds": round(float(np.mean(d["accs"])), 5),
            "folds": d["accs"], "n_per_fold": d["ns"], "n_correct_per_fold": d["cors"],
            "n": int(sum(d["ns"])), "n_correct": int(sum(d["cors"])),
            "features_per_fold": d["feats"], "sec_per_fold": d["secs"],
            "src": "fold2_B0_*.json"}


def main() -> int:
    b0 = {f: load_folds("B0", f) for f in CALIBERS}
    ref = {"A": {f: load_folds("A", f) for f in CALIBERS},
           "C": {f: load_folds("C", f) for f in CALIBERS},
           "B": {f: load_folds("B", f) for f in CALIBERS}}
    ref["A"]["random"] = load_a_random_baseline()      # random 口径的 A 沿用上一轮（同折已复核）
    ref["A"]["random"]["src_note"] = "fold_A_random_*.json (上一轮，同一套 StratifiedKFold(rs=42))"

    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": "B0 归因臂：B 的静态列但 te_multi 只做 GEO（无交互类 TE）。"
                   "与 B 只差「交互类 TE」一块 ⇒ 归因 B 掉的分数来自交互类 TE 还是静态列本身；"
                   "group 口径回答该 TE 在没见过的街区（跨 geo3）上是否也伤。",
        "definition": {"B": "C + 交互/派生/频次/聚类静态列 + te_multi(GEO+INTER_TE)",
                       "B0": "C + 同一套静态列 + te_multi(仅 GEO)",
                       "diff_B_vs_B0": "仅交互类 TE（INTER_TE 11 列 × 3 类 one-vs-rest）"},
        "fold_script": "src/richter_fold2.py --variant B0 --fold K --folds random|group",
    }
    for f in CALIBERS:
        out[f"B0_{f}"] = block(b0[f])

    # 配对检验（只在 5 折齐全时算；B0 与参照用同一套折）
    comp = {}
    for f in CALIBERS:
        if b0[f]["missing"]:
            comp[f] = {"skipped": f"B0 缺折 {b0[f]['missing']}"}
            continue
        comp[f] = {}
        for v in ("A", "C", "B"):
            if ref[v][f]["missing"] if "missing" in ref[v][f] else False:
                comp[f][f"B0_minus_{v}"] = f"{v} 缺折，跳过"
                continue
            comp[f][f"B0_minus_{v}"] = paired(b0[f], ref[v][f])
        # 反向读法：B−B0 = 交互类 TE 单独造成的伤害
        comp[f]["B_minus_B0(交互类TE的代价)"] = paired(ref["B"][f], b0[f])
    out["paired_folds"] = comp

    # 参照臂的数字（同一套折，便于一眼对照；来源与 summary_fold2.json 相同的逐折文件）
    ctx = {}
    for v in ("A", "C", "B"):
        for f in CALIBERS:
            r = ref[v][f]
            if r["missing"] if "missing" in r else False:
                continue
            ctx[f"{v}_{f}"] = {"acc": round(sum(r["cors"]) / sum(r["ns"]), 5),
                               "folds": r["accs"]}
    out["reference_arms"] = ctx

    (OUT / "summary_B0.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n")

    # —— 人读摘要（stdout） ——
    for f in CALIBERS:
        b = out[f"B0_{f}"]
        print(f"\n== B0 {f} ==")
        if "acc" not in b:
            print(f"   缺折 {b['missing_folds']}（已完成 {len(b['partial_folds'])} 折）⇒ 不出均值")
            continue
        print(f"   OOF acc = {b['acc']:.5f}   逐折均值 = {b['mean_of_folds']:.5f}   逐折 {b['folds']}")
        print(f"   features/折 = {sorted(set(b['features_per_fold']))}   sec = {b['sec_per_fold']}")
        for k, v in comp[f].items():
            if isinstance(v, str):
                print(f"   {k}: {v}")
            else:
                print(f"   {k}: {v['mean']:+.5f} ± {v['se']:.5f} (t={v['t']:+.2f}) "
                      f"{'显著' if v['significant'] else '不显著（噪声）'}")
        for v in ("A", "C", "B"):
            key = f"{v}_{f}"
            if key in ctx:
                print(f"   [参照] {key} OOF = {ctx[key]['acc']:.5f}  逐折 {ctx[key]['folds']}")
    print(f"\nwrote {OUT/'summary_B0.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
