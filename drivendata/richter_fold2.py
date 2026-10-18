#!/usr/bin/env python3
"""Richter —— **单折**跑手 v2（补齐 v4 新特征的 5 折同口径对照）。

为什么有这个脚本：`richter_v4.py`（一变体跑全 5 折）在被机器打满时 4 分钟都走不完折 0，
且它里面的 `match_stats` 是**泄漏版**（训练折用含自己标签的组均值）。本脚本：

  * 每个进程只跑**一折**（5 个进程各一折 = 同一套 5 折 OOF，逐折可配对）；
  * `match_stats` 用 **leave-one-out**（单例键组退回全局均值）—— 泄漏版在折 0 上崩到 0.588，已作废；
  * 折口径与 `richter_fold.py` 完全一致（A/C 数字与已跑结果逐位对齐，作为"尺子"）；
  * 新增变体 **B** = C + 类别交互 + 派生数值 + 地理聚类（无经纬度 ⇒ 用 geo_level_3 的特征剖面 KMeans）。

变体：
  A = v2 配置（原始列 + 单列 geo TE，iter200/lr0.08/leaves63）
  C = v3 配方（原始列+3 频次列 + 多类 geo TE，iter420/lr0.07）+ key_full/key_coarse 匹配统计(LOO)
  B = C + 交互/派生/聚类静态列 + 交互类 TE(GEO+INTER_TE)

折口径：
  random = StratifiedKFold(5, shuffle=True, random_state=42)   ← 与榜分 0.7438 同口径
  group  = GroupKFold(5) by geo_level_3_id                     ← "没见过的地方"副尺

用法：python3 src/richter_fold2.py --variant A|C|B --fold K [--folds random|group]
落盘：out/richter_v4/fold2_{variant}_{folds}_{K}.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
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


# ---------------------------------------------------------------- 目标编码
def te_single(tr, va, y, cols):
    """v2 口径：单列回归均值 TE。"""
    gmean = float(np.mean(y))
    tr, va = tr.copy(), va.copy()
    for c in cols:
        st = pd.DataFrame({"k": tr[c].values, "y": y}).groupby("k")["y"].agg(["mean", "count"])
        sm = (st["mean"] * st["count"] + gmean * PRIOR_W) / (st["count"] + PRIOR_W)
        tr[c + "_te"] = tr[c].map(sm).astype(float)
        va[c + "_te"] = va[c].map(sm).astype(float).fillna(gmean)
    return tr, va


def te_multi(tr, va, y, cols):
    """v3 口径：多类（one-vs-rest）平滑 TE。"""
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


def match_stats(tr, va, y, keycols, prior=5.0):
    """折内「同键」标签统计（**训练折 leave-one-out**）。

    ⚠️ 教训（2026-10-06）：直接用含自己标签的组均值 = 泄漏。本赛键组绝大多数是单例 ⇒
    训练折上该特征 ≈ 抄答案，验证折 ~90% 是 NaN ⇒ 折 0 从 0.742 崩到 0.588（见 fold_C_random_0_LEAKY.json）。
    LOO：训练折用 (组内标签和 − 自己) / (组内计数 − 1)，单例组退回全局均值；验证折照常用组均值。
    """
    gmean = float(np.mean(y))
    tr, va = tr.copy(), va.copy()
    for kc in keycols:
        df = pd.DataFrame({"k": tr[kc].values, "y": y.astype(float)})
        st = df.groupby("k")["y"].agg(["mean", "count", "sum"])
        cnt_tr = tr[kc].map(st["count"]).astype(float)
        sum_tr = tr[kc].map(st["sum"]).astype(float)
        n_other = (cnt_tr - 1.0).clip(lower=0.0)
        loo = ((sum_tr - y) / n_other.where(n_other > 0, np.nan)).astype(float)
        loo = loo.where(n_other > 0, gmean)
        tr[kc + "_m"] = ((loo * n_other + gmean * prior) / (n_other + prior)).astype(float)
        sm_va = (st["mean"] * st["count"] + gmean * prior) / (st["count"] + prior)
        va[kc + "_m"] = va[kc].map(sm_va).astype(float)
        tr[kc + "_n"] = cnt_tr.fillna(0.0)
        va[kc + "_n"] = va[kc].map(st["count"]).astype(float).fillna(0.0)
    return tr, va


def model(it, lr, leaves=63):
    return HistGradientBoostingClassifier(
        max_iter=it, learning_rate=lr, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features="from_dtype", random_state=0)


# ------------------------------------------------------- 变体 B 的静态特征
INTER_COLS = ["geo2_x_found", "geo1_x_found", "roof_x_ground", "plan_x_land",
              "pos_x_plan", "found_x_ground", "age_bin", "geo3_x_agebin", "geo2_x_agebin"]
INTER_TE = ["geo2_x_found", "geo3_x_agebin", "geo2_x_agebin", "roof_x_ground", "plan_x_land",
            "pos_x_plan", "found_x_ground", "geo3_clu12", "geo3_clu40", "geo1_x_found", "age_bin"]


def cat_join(df, cols):
    s = df[cols[0]].astype(str)
    for c in cols[1:]:
        s = s + "_" + df[c].astype(str)
    return s


def add_pair(A, B, cols, name):
    """train/test 共用同一套类别（只用特征 ⇒ 无标签泄漏）。"""
    a, b = cat_join(A, cols), cat_join(B, cols)
    cats = pd.Index(sorted(set(a.unique()) | set(b.unique())))
    A[name] = pd.Categorical(a, categories=cats)
    B[name] = pd.Categorical(b, categories=cats)


def build_b_static(A, B):
    """交互列 + 派生数值 + 频次 + 地理聚类（全部只看特征，无标签）。"""
    super_cols = [c for c in A.columns if c.startswith("has_superstructure_")]
    for name, cols in [("geo2_x_found", ["geo_level_2_id", "foundation_type"]),
                       ("geo1_x_found", ["geo_level_1_id", "foundation_type"]),
                       ("roof_x_ground", ["roof_type", "ground_floor_type"]),
                       ("plan_x_land", ["plan_configuration", "land_surface_condition"]),
                       ("pos_x_plan", ["position", "plan_configuration"]),
                       ("found_x_ground", ["foundation_type", "ground_floor_type"])]:
        add_pair(A, B, cols, name)

    bins = [-1, 0, 5, 10, 20, 30, 40, 50, 10**6]
    lab = ["a0", "a1_5", "a6_10", "a11_20", "a21_30", "a31_40", "a41_50", "a51p"]
    A["age_bin"] = pd.Categorical(pd.cut(A["age"], bins=bins, labels=lab).astype(str), categories=lab)
    B["age_bin"] = pd.Categorical(pd.cut(B["age"], bins=bins, labels=lab).astype(str), categories=lab)
    add_pair(A, B, ["geo_level_3_id", "age_bin"], "geo3_x_agebin")
    add_pair(A, B, ["geo_level_2_id", "age_bin"], "geo2_x_agebin")

    A["n_super"] = A[super_cols].sum(axis=1).astype(float)
    B["n_super"] = B[super_cols].sum(axis=1).astype(float)
    for nm, fn in [("area_over_height", lambda d: d["area_percentage"] / (d["height_percentage"] + 1e-6)),
                   ("floors_x_height", lambda d: d["count_floors_pre_eq"] * d["height_percentage"]),
                   ("age_x_floors", lambda d: d["age"] * d["count_floors_pre_eq"]),
                   ("area_x_height", lambda d: d["area_percentage"] * d["height_percentage"])]:
        A[nm] = fn(A).astype(float)
        B[nm] = fn(B).astype(float)

    for c in GEO:
        vc = pd.concat([A[c], B[c]], axis=0).value_counts()
        A[c + "_cnt"] = A[c].map(vc).astype(float)
        B[c + "_cnt"] = B[c].map(vc).astype(float)
    for c in ["geo2_x_found", "geo3_x_agebin", "geo_level_3_id"]:
        vc = pd.concat([A[c].astype(str), B[c].astype(str)]).value_counts()
        A[c + "_cnt2"] = A[c].astype(str).map(vc).astype(float)
        B[c + "_cnt2"] = B[c].astype(str).map(vc).astype(float)

    # 地理聚类：**本赛没有经纬度**（39 列里只有行政 ID）⇒ 用 geo_level_3 的"特征剖面"代替坐标
    prof_src = ["age", "area_percentage", "height_percentage", "count_floors_pre_eq", "n_super"]
    oh = [c for c in ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
                      "other_floor_type", "position", "plan_configuration", "legal_ownership_status",
                      "geo_level_1_id"] if c in A.columns]
    tmp = A[prof_src + oh + ["geo_level_3_id"]].copy()
    prof = pd.get_dummies(tmp, columns=oh, dummy_na=False).groupby("geo_level_3_id").mean()
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    for k in (12, 40):
        km = KMeans(n_clusters=k, n_init=6, random_state=0).fit(prof.values)
        lab_map = pd.Series(km.labels_, index=prof.index)
        # test 里 0.38% 的 geo3 不在 train 剖面里 ⇒ -1 兜底（否则 map 出 NaN，类别里没有 "nan"）
        cls = pd.Index([f"c{k}_{i}" for i in range(k)] + [f"c{k}_-1"])
        for D in (A, B):
            s = D["geo_level_3_id"].map(lab_map).fillna(-1).astype(int).astype(str)
            D[f"geo3_clu{k}"] = pd.Categorical("c%d_" % k + s, categories=cls)
    log(f"B 静态特征完成：{prof.shape[0]} 个 geo_level_3，KMeans k=12/40；交互列 {len(INTER_COLS)}")
    return ["geo2_x_found", "geo3_x_agebin"]      # _cnt2 已建，返回值仅为可读性占位


def main() -> int:
    ap = argparse.ArgumentParser()
    # B0 = **归因臂**（2026-10-06 重启补跑时加，A/C/B 行为一字未改）：
    #      B0 = C + B 的静态列（交互/派生/频次/聚类），但 te_multi **只做 GEO**（不做交互类 TE）
    #      ⇒ B0 与 B 只差"交互类 TE"这一块，用来判定 B 掉 0.032 到底是
    #        ① 细粒度键的 TE 自泄漏（交互类 TE） 还是 ② 多出来的静态列本身在添乱
    ap.add_argument("--variant", required=True, choices=["A", "C", "B", "B0"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", default="random", choices=["random", "group"])
    args = ap.parse_args()

    Xtr = pd.read_csv(DATA / "train_values.csv")
    y = pd.read_csv(DATA / "train_labels.csv")["damage_grade"].values
    A = prep(Xtr)
    # 键的"结构列" = 原 38 列去掉 geo ⇒ 三变体的 key_full 完全一致（与 richter_fold.py 同口径）
    struct = [c for c in A.columns if c not in GEO]

    if args.variant in ("B", "B0"):
        B = prep(pd.read_csv(DATA / "test_values.csv"))
        B = B[[c for c in A.columns if c in B.columns]]
        build_b_static(A, B)          # 内含 GEO 的 _cnt 频次列
        del B
    elif args.variant == "C":
        # v3 口径：train+test 合起来数频次（无标签），逐列
        T = pd.read_csv(DATA / "test_values.csv", usecols=GEO)
        for c in GEO:
            vc = pd.concat([A[c], T[c]], axis=0).value_counts()
            A[c + "_cnt"] = A[c].map(vc).astype(float)
        del T
    KEYS = ["key_full", "key_coarse"]
    FEAT_COLS = [c for c in A.columns if c not in KEYS]
    log(f"variant={args.variant} 静态列={len(FEAT_COLS)}")

    # 键：64 位行哈希（等价类与字符串拼接完全相同，快 ~100 倍）
    A["key_full"] = pd.util.hash_pandas_object(A[GEO + struct], index=False).astype("uint64")
    A["key_coarse"] = pd.util.hash_pandas_object(
        A[["geo_level_3_id", "count_floors_pre_eq", "age", "area_percentage",
           "height_percentage", "foundation_type", "roof_type"]], index=False).astype("uint64")

    if args.folds == "random":
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(A, y))
    else:
        splits = list(GroupKFold(n_splits=5).split(A, y, groups=Xtr["geo_level_3_id"].values))
    tr_idx, va_idx = splits[args.fold]
    log(f"variant={args.variant} fold={args.fold}/{args.folds} train={len(tr_idx)} valid={len(va_idx)}")

    C_COLS = FEAT_COLS + KEYS          # A/C：全部静态列（含原始 geo 列）
    if args.variant == "A":
        tr_f, va_f = A.iloc[tr_idx][FEAT_COLS], A.iloc[va_idx][FEAT_COLS]
        tr_f, va_f = te_single(tr_f, va_f, y[tr_idx], GEO)
        it, lr = 200, 0.08
    elif args.variant == "C":
        tr_f, va_f = A.iloc[tr_idx][C_COLS], A.iloc[va_idx][C_COLS]
        tr_f, va_f = te_multi(tr_f, va_f, y[tr_idx], GEO)
        tr_f, va_f = match_stats(tr_f, va_f, y[tr_idx], KEYS)
        tr_f, va_f = tr_f.drop(columns=KEYS), va_f.drop(columns=KEYS)
        it, lr = 420, 0.07
    else:
        tr_f, va_f = A.iloc[tr_idx][C_COLS], A.iloc[va_idx][C_COLS]
        tr_f, va_f = te_multi(tr_f, va_f, y[tr_idx],
                              GEO + (INTER_TE if args.variant == "B" else []))
        tr_f, va_f = match_stats(tr_f, va_f, y[tr_idx], KEYS)
        tr_f, va_f = tr_f.drop(columns=KEYS), va_f.drop(columns=KEYS)
        # HistGB 只接受基数 <= 255 的类别列（实测 geo2_x_found 有 3391 类 ⇒ 直接 ValueError）。
        # 高基数交互列**只保留其 TE 版本**（信息不丢，只是换成了数值编码）。
        hi = [c for c in tr_f.columns
              if isinstance(tr_f[c].dtype, pd.CategoricalDtype) and tr_f[c].cat.categories.size > 200]
        if hi:
            log(f"丢高基数类别列（>200 类，已由其 TE 代表）: {hi}")
            tr_f, va_f = tr_f.drop(columns=hi), va_f.drop(columns=hi)
        it, lr = 420, 0.07

    log(f"features={tr_f.shape[1]}  fitting iter={it} lr={lr}")
    m = model(it, lr)
    m.fit(tr_f, y[tr_idx])
    p = m.predict(va_f)
    acc = float(accuracy_score(y[va_idx], p))
    n_correct = int((p == y[va_idx]).sum())
    log(f"FOLD {args.fold} {args.variant} acc={acc:.5f} n={len(va_idx)} correct={n_correct}")
    (OUT / f"fold2_{args.variant}_{args.folds}_{args.fold}.json").write_text(json.dumps({
        "variant": args.variant, "fold": args.fold, "folds": args.folds, "acc": round(acc, 5),
        "n": int(len(va_idx)), "n_correct": n_correct, "features": int(tr_f.shape[1]),
        "iter": it, "lr": lr, "sec": round(time.time() - T0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
