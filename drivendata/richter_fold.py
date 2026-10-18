#!/usr/bin/env python3
"""Richter —— **单折**跑手（为机器被别的会话打满时准备的并行版）。

用法：python3 src/richter_fold.py --variant A|C --fold K [--folds random|group]

折口径与 v3 完全一致：`StratifiedKFold(5, shuffle=True, random_state=42)`，
split 顺序相同 ⇒ 5 个进程各跑一折，合起来就是**同一套 5 折 OOF**（逐折配对可比）。

  A = v2 配置（原始列 + 单列 geo TE，iter200/lr0.08/leaves63）  ← 本轮补跑的基线
  C = v3 配置（原列+3 频次列 + 多类 geo TE，iter420/lr0.07）+ **全特征键匹配统计**（新特征）

每折落 out/richter_v4/fold_{variant}_{folds}_{K}.json（acc / n / n_correct / 耗时 / 特征数）。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "richter"
OUT = ROOT / "out" / "richter_v4"
OUT.mkdir(parents=True, exist_ok=True)
GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
CLASSES = [1, 2, 3]
PRIOR_W = 20.0
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def prep(df):
    df = df.drop(columns=[c for c in ["building_id"] if c in df.columns]).copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and c not in GEO:
            df[c] = df[c].astype("category")
    return df


def te_single(tr, va, y, cols):
    gmean = float(np.mean(y))
    tr, va = tr.copy(), va.copy()
    for c in cols:
        st = pd.DataFrame({"k": tr[c].values, "y": y}).groupby("k")["y"].agg(["mean", "count"])
        sm = (st["mean"] * st["count"] + gmean * PRIOR_W) / (st["count"] + PRIOR_W)
        tr[c + "_te"] = tr[c].map(sm).astype(float)
        va[c + "_te"] = va[c].map(sm).astype(float).fillna(gmean)
    return tr, va


def te_multi(tr, va, y, cols):
    gprior = np.array([float(np.mean(y == k)) for k in CLASSES])
    tr, va = tr.copy(), va.copy()
    for c in cols:
        for j, k in enumerate(CLASSES):
            t = (y == k).astype(float)
            st = pd.DataFrame({"k": tr[c].values, "y": t}).groupby("k")["y"].agg(["mean", "count"])
            sm = (st["mean"] * st["count"] + gprior[j] * PRIOR_W) / (st["count"] + PRIOR_W)
            tr[f"{c}_te{k}"] = tr[c].map(sm).astype(float).fillna(gprior[j])
            va[f"{c}_te{k}"] = va[c].map(sm).astype(float).fillna(gprior[j])
    return tr, va


def match_stats(tr, va, y, keycol, prior=5.0):
    """同键标签统计（**训练折用 leave-one-out**）。

    ⚠️ 教训：直接把"含自己标签"的组均值给训练折 = 泄漏。单例键组（本赛占绝大多数）时
    组均值 ≈ 自己的答案 ⇒ 模型在训练折上把它当神谕，验证折 90% 是 NaN ⇒ 折 0 从 0.742 崩到 0.588。
    LOO 版：训练折用 (组内标签和 − 自己) / (组内计数 − 1)，验证折照常用组均值。
    """
    gmean = float(np.mean(y))
    df = pd.DataFrame({"k": tr[keycol].values, "y": y.astype(float)})
    st = df.groupby("k")["y"].agg(["mean", "count", "sum"])
    cnt_tr = tr[keycol].map(st["count"]).astype(float)
    sum_tr = tr[keycol].map(st["sum"]).astype(float)
    n_other = (cnt_tr - 1.0).clip(lower=0.0)
    loo = ((sum_tr - y) / n_other.where(n_other > 0, np.nan)).astype(float)
    loo = loo.where(n_other > 0, gmean)                    # 单例组 ⇒ 退回全局均值
    tr[keycol + "_m"] = ((loo * n_other + gmean * prior) / (n_other + prior)).astype(float)
    sm_va = (st["mean"] * st["count"] + gmean * prior) / (st["count"] + prior)
    va[keycol + "_m"] = va[keycol].map(sm_va).astype(float)
    tr[keycol + "_n"] = cnt_tr.fillna(0.0)
    va[keycol + "_n"] = va[keycol].map(st["count"]).astype(float).fillna(0.0)
    return tr, va


def model(it, lr, leaves=63):
    return HistGradientBoostingClassifier(
        max_iter=it, learning_rate=lr, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features="from_dtype", random_state=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["A", "C"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", default="random", choices=["random", "group"])
    args = ap.parse_args()

    Xtr = pd.read_csv(DATA / "train_values.csv")
    y = pd.read_csv(DATA / "train_labels.csv")["damage_grade"].values
    A = prep(Xtr)
    if args.folds == "random":
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(A, y))
    else:
        splits = list(GroupKFold(n_splits=5).split(A, y, groups=Xtr["geo_level_3_id"].values))
    tr_idx, va_idx = splits[args.fold]
    log(f"variant={args.variant} fold={args.fold}/{args.folds} train={len(tr_idx)} valid={len(va_idx)}")

    if args.variant == "A":
        tr_f, va_f = A.iloc[tr_idx], A.iloc[va_idx]
        tr_f, va_f = te_single(tr_f, va_f, y[tr_idx], GEO)
        it, lr = 200, 0.08
    else:
        # 频次编码：**逐列**、train+test 合起来数（与 v3 完全同口径）
        T = pd.read_csv(DATA / "test_values.csv", usecols=GEO)
        for c in GEO:
            vc = pd.concat([A[c], T[c]], axis=0).value_counts()
            A[c + "_cnt"] = A[c].map(vc).astype(float)
        # 全特征键：用 64 位行哈希代替字符串拼接（等价类完全相同，快 100 倍）
        struct = [c for c in A.columns if c not in GEO and not c.endswith("_cnt")]
        A["key_full"] = pd.util.hash_pandas_object(A[GEO + struct], index=False).astype("uint64")
        tr_f, va_f = A.iloc[tr_idx], A.iloc[va_idx]
        tr_f, va_f = te_multi(tr_f, va_f, y[tr_idx], GEO)
        tr_f, va_f = match_stats(tr_f, va_f, y[tr_idx], "key_full")
        tr_f = tr_f.drop(columns=["key_full"])
        va_f = va_f.drop(columns=["key_full"])
        it, lr = 420, 0.07

    log(f"features={tr_f.shape[1]}  fitting iter={it} lr={lr}")
    m = model(it, lr)
    m.fit(tr_f, y[tr_idx])
    p = m.predict(va_f)
    acc = float(accuracy_score(y[va_idx], p))
    n_correct = int((p == y[va_idx]).sum())
    log(f"FOLD {args.fold} {args.variant} acc={acc:.5f} n={len(va_idx)} correct={n_correct}")
    (OUT / f"fold_{args.variant}_{args.folds}_{args.fold}.json").write_text(json.dumps({
        "variant": args.variant, "fold": args.fold, "folds": args.folds, "acc": round(acc, 5),
        "n": int(len(va_idx)), "n_correct": n_correct, "features": int(tr_f.shape[1]),
        "iter": it, "lr": lr, "sec": round(time.time() - T0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
