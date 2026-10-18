#!/usr/bin/env python3
"""Richter 第五轮（2026-10-06 10:2x）—— 同口径 5 折「配对」对照 + 新特征筛选。

上一轮的缺口：v3 只跑了折 0 的 v2 配置对照，**v2 配置从未跑过完整 5 折**；
且 3 折(v1)/5 折(v2,v3) 之间数字不可比。本脚本一次解决：

  * **同一套折**（StratifiedKFold 5, random_state=42 —— 与 v3 完全相同）内，
    对每个变体训练并留 OOF ⇒ 全部数字**逐折配对**、可加减比较；
  * 变体：
      A  = v2 配置（单列 geo TE, iter200/lr0.08/leaves63）        ← 本轮补跑的基线
      C  = v3 配置 + **全特征键匹配统计**（key_full / key_geo3struct 的折内均值+频次）
      B  = C + **类别交互**（geo2×foundation、roof×ground、plan×land、geo3×agebin …）
             + **地理聚类**（无经纬度 ⇒ 用 geo_level_3 的「特征剖面」KMeans 聚类，再折内 TE）
  * 标注 v3 配置的参照值（同一套折，来自 logs/richter_v3.log）：
      折 0-4 = 0.74166 / 0.74449 / 0.74543 / 0.74492 / 0.74200 ⇒ 0.74370
  * `--folds group` 时改用 **GroupKFold(geo_level_3_id)** 做副尺（"没见过的地方"口径）。

产出 out/richter_v4/{cv_metrics.json, oof_*.npy, submission.csv, note.txt}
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
from sklearn.metrics import accuracy_score, f1_score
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


def prep(df: pd.DataFrame, drop_id: bool = True) -> pd.DataFrame:
    if drop_id:
        df = df.drop(columns=[c for c in ["building_id"] if c in df.columns])
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and c not in GEO:
            df[c] = df[c].astype("category")
    return df


def cat_join(df: pd.DataFrame, cols, name: str) -> pd.Series:
    s = df[cols[0]].astype(str)
    for c in cols[1:]:
        s = s + "_" + df[c].astype(str)
    return s


def add_pair(A: pd.DataFrame, B: pd.DataFrame, cols, name: str):
    """在 train/test 上建同一套类别的交互列（只用特征，无标签 ⇒ 无泄漏）。"""
    a, b = cat_join(A, cols, name), cat_join(B, cols, name)
    cats = pd.Index(sorted(set(a.unique()) | set(b.unique())))
    A[name] = pd.Categorical(a, categories=cats)
    B[name] = pd.Categorical(b, categories=cats)


def add_numeric(A, B, name, fn):
    A[name] = fn(A).astype(float)
    B[name] = fn(B).astype(float)


SUPER = None


def build_static(A: pd.DataFrame, B: pd.DataFrame) -> dict:
    """静态特征（无标签）：交互列、派生数值、键字符串、地理聚类。"""
    global SUPER
    SUPER = [c for c in A.columns if c.startswith("has_superstructure_")]

    # ---- 类别交互 ----
    for name, cols in [
        ("geo2_x_found", ["geo_level_2_id", "foundation_type"]),
        ("geo1_x_found", ["geo_level_1_id", "foundation_type"]),
        ("roof_x_ground", ["roof_type", "ground_floor_type"]),
        ("plan_x_land", ["plan_configuration", "land_surface_condition"]),
        ("pos_x_plan", ["position", "plan_configuration"]),
        ("found_x_ground", ["foundation_type", "ground_floor_type"]),
    ]:
        add_pair(A, B, cols, name)

    # age 分箱（有序语义，用类别表达）
    bins = [-1, 0, 5, 10, 20, 30, 40, 50, 10**6]
    lab = ["a0", "a1_5", "a6_10", "a11_20", "a21_30", "a31_40", "a41_50", "a51p"]
    A["age_bin"] = pd.Categorical(pd.cut(A["age"], bins=bins, labels=lab).astype(str), categories=lab)
    B["age_bin"] = pd.Categorical(pd.cut(B["age"], bins=bins, labels=lab).astype(str), categories=lab)
    add_pair(A, B, ["geo_level_3_id", "age_bin"], "geo3_x_agebin")
    add_pair(A, B, ["geo_level_2_id", "age_bin"], "geo2_x_agebin")

    # ---- 派生数值 ----
    add_numeric(A, B, "n_super", lambda d: d[SUPER].sum(axis=1))
    add_numeric(A, B, "area_over_height", lambda d: d["area_percentage"] / (d["height_percentage"] + 1e-6))
    add_numeric(A, B, "floors_x_height", lambda d: d["count_floors_pre_eq"] * d["height_percentage"])
    add_numeric(A, B, "age_x_floors", lambda d: d["age"] * d["count_floors_pre_eq"])
    add_numeric(A, B, "area_x_height", lambda d: d["area_percentage"] * d["height_percentage"])

    # ---- 频次编码（train+test 一起数，无标签）----
    for c in GEO:
        vc = pd.concat([A[c], B[c]]).value_counts()
        A[c + "_cnt"] = A[c].map(vc).astype(float)
        B[c + "_cnt"] = B[c].map(vc).astype(float)
    for c in ["geo2_x_found", "geo3_x_agebin", "geo_level_3_id"]:
        vc = pd.concat([A[c].astype(str), B[c].astype(str)]).value_counts()
        A[c + "_cnt2"] = A[c].astype(str).map(vc).astype(float)
        B[c + "_cnt2"] = B[c].astype(str).map(vc).astype(float)

    # ---- 地理聚类：用 geo_level_3 的「特征剖面」做 KMeans（无经纬度，用剖面代替坐标）----
    prof_src = ["age", "area_percentage", "height_percentage", "count_floors_pre_eq", "n_super"]
    oh_cols = [c for c in A.columns if c in
               ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
                "other_floor_type", "position", "plan_configuration", "legal_ownership_status",
                "geo_level_1_id"]]
    tmp = A[prof_src + oh_cols + ["geo_level_3_id"]].copy()
    prof = pd.get_dummies(tmp, columns=oh_cols, dummy_na=False).groupby("geo_level_3_id").mean()
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    km = KMeans(n_clusters=2, n_init=10, random_state=0)  # 占位，下面按 k 重跑
    for k in (12, 40):
        km = KMeans(n_clusters=k, n_init=6, random_state=0).fit(prof.values)
        lab_map = pd.Series(km.labels_, index=prof.index)
        cls = pd.Index([f"c{k}_{i}" for i in range(k)])
        A[f"geo3_clu{k}"] = pd.Categorical(A["geo_level_3_id"].map(lab_map).astype(str), categories=cls)
        B[f"geo3_clu{k}"] = pd.Categorical(B["geo_level_3_id"].map(lab_map).astype(str), categories=cls)
    log(f"KMeans 地理聚类完成 (k=12/40, {prof.shape[0]} 个 geo_level_3)")

    # ---- 键字符串（供折内匹配统计；只用特征）----
    struct = [c for c in A.columns if c not in GEO + ["building_id"]]
    keys = {
        "key_full": GEO + struct,                      # 全特征键（含 geo3）
        "key_geo3struct": ["geo_level_3_id"] + struct,  # 同全键（显式）
        "key_coarse": ["geo_level_3_id", "count_floors_pre_eq", "age", "area_percentage",
                       "height_percentage", "foundation_type", "roof_type"],
    }
    keyinfo = {}
    for name, cols in keys.items():
        A[name] = cat_join(A, cols, name)
        B[name] = cat_join(B, cols, name)
        keyinfo[name] = cols
    # 粗键：去掉 geo3
    A["key_nogeo"] = cat_join(A, struct, "x")
    B["key_nogeo"] = cat_join(B, struct, "x")
    return keyinfo


def te_multi(tr: pd.DataFrame, va: pd.DataFrame, y: np.ndarray, cols):
    """折内多类目标编码（v3 口径）。"""
    gprior = np.array([float(np.mean(y == k)) for k in CLASSES])
    tr, va = tr.copy(), va.copy()
    for c in cols:
        for j, k in enumerate(CLASSES):
            t = (y == k).astype(float)
            st = pd.DataFrame({"k": tr[c].values, "y": t}).groupby("k")["y"].agg(["mean", "count"])
            sm = (st["mean"] * st["count"] + gprior[j] * PRIOR_W) / (st["count"] + PRIOR_W)
            nm = f"{c}_te{k}"
            tr[nm] = tr[c].map(sm).astype(float).fillna(gprior[j])
            va[nm] = va[c].map(sm).astype(float).fillna(gprior[j])
    return tr, va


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


def match_stats(tr: pd.DataFrame, va: pd.DataFrame, y: np.ndarray, keycols, prior: float = 5.0):
    """折内「同键」标签统计：平滑均值 + 频次 + 组内标签纯度。（键不含标签）"""
    gmean = float(np.mean(y))
    tr, va = tr.copy(), va.copy()
    for kc in keycols:
        st = pd.DataFrame({"k": tr[kc].values, "y": y}).groupby("k")["y"].agg(["mean", "count", "std"])
        sm = (st["mean"] * st["count"] + gmean * prior) / (st["count"] + prior)
        tr[kc + "_m"] = tr[kc].map(sm).astype(float)
        va[kc + "_m"] = va[kc].map(sm).astype(float)
        tr[kc + "_n"] = tr[kc].map(st["count"]).astype(float).fillna(0.0)
        va[kc + "_n"] = va[kc].map(st["count"]).astype(float).fillna(0.0)
    return tr, va


def model(iter_, lr, leaves=63):
    return HistGradientBoostingClassifier(
        max_iter=iter_, learning_rate=lr, max_leaf_nodes=leaves,
        min_samples_leaf=40, l2_regularization=1.0,
        categorical_features="from_dtype", random_state=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", choices=["random", "group"], default="random")
    ap.add_argument("--variants", default="A,C,B")
    ap.add_argument("--write-sub", default="")
    args = ap.parse_args()

    Xtr = pd.read_csv(DATA / "train_values.csv")
    ytr = pd.read_csv(DATA / "train_labels.csv")["damage_grade"].values
    Xte = pd.read_csv(DATA / "test_values.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    A, B = prep(Xtr), prep(Xte)
    B = B[A.columns]
    BASE_COLS = list(A.columns)                     # v2/v3 的原始特征列
    keyinfo = build_static(A, B)
    KEY_COLS = [c for c in A.columns if c.startswith("key_")]
    NEW_COLS = [c for c in A.columns if c not in BASE_COLS and c not in KEY_COLS
                and not c.endswith("_cnt")]
    V3_COLS = BASE_COLS + [g + "_cnt" for g in GEO]
    B_COLS = V3_COLS + NEW_COLS
    log(f"train={A.shape} test={B.shape} | base={len(BASE_COLS)} new={len(NEW_COLS)} key_cols={KEY_COLS}")

    if args.folds == "random":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(A, ytr))
    else:
        g = Xtr["geo_level_3_id"].values
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(A, ytr, groups=g))
    log(f"折口径 = {args.folds}；变体 = {args.variants}")

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    oof = {v: np.zeros(len(A), dtype=int) for v in variants}
    fold_acc = {v: [] for v in variants}

    INTER_TE = ["geo2_x_found", "geo3_x_agebin", "geo2_x_agebin", "roof_x_ground",
                "plan_x_land", "pos_x_plan", "found_x_ground", "geo3_clu12", "geo3_clu40",
                "geo1_x_found", "age_bin"]
    MATCH_KEYS = ["key_full", "key_coarse"]

    for k, (tr_idx, va_idx) in enumerate(splits):
        Atr_f, Ava_f = A.iloc[tr_idx], A.iloc[va_idx]
        ytr_f = ytr[tr_idx]
        # --- 各变体的特征矩阵（折内计算，验证折标签绝不参与）---
        feats = {}

        a_f, av_f = Atr_f[BASE_COLS], Ava_f[BASE_COLS]
        c_f, cv_f = Atr_f[V3_COLS + MATCH_KEYS], Ava_f[V3_COLS + MATCH_KEYS]
        b_f, bv_f = Atr_f[B_COLS + MATCH_KEYS], Ava_f[B_COLS + MATCH_KEYS]
        # A: v2 配置（原始列 + 单列 geo TE，iter200）
        a_tr, a_va = te_single(a_f, av_f, ytr_f, GEO)
        feats["A"] = (a_tr, a_va, (200, 0.08))
        # C: v3 特征（原列+3 频次列 + 多类 TE）+ 键匹配统计
        c_tr, c_va = te_multi(c_f, cv_f, ytr_f, GEO)
        c_tr, c_va = match_stats(c_tr, c_va, ytr_f, MATCH_KEYS)
        feats["C"] = (c_tr.drop(columns=MATCH_KEYS), c_va.drop(columns=MATCH_KEYS), (420, 0.07))
        # B: C + 交互/派生/聚类列 + 交互类 TE
        b_tr, b_va = te_multi(b_f, bv_f, ytr_f, GEO + INTER_TE)
        b_tr, b_va = match_stats(b_tr, b_va, ytr_f, MATCH_KEYS)
        feats["B"] = (b_tr.drop(columns=MATCH_KEYS), b_va.drop(columns=MATCH_KEYS), (420, 0.07))

        for v in variants:
            tr_f, va_f, (it, lr) = feats[v]
            m = model(it, lr)
            m.fit(tr_f, ytr_f)
            p = m.predict(va_f)
            oof[v][va_idx] = p
            acc = accuracy_score(ytr[va_idx], p)
            fold_acc[v].append(acc)
            log(f"  fold {k}  {v}: acc={acc:.5f}   feats={tr_f.shape[1]}")
        del feats
    res = {}
    for v in variants:
        acc = float(accuracy_score(ytr, oof[v]))
        f1 = float(f1_score(ytr, oof[v], average="macro"))
        res[v] = {"acc": round(acc, 5), "macro_f1": round(f1, 5),
                  "folds": [round(x, 5) for x in fold_acc[v]],
                  "mean_of_folds": round(float(np.mean(fold_acc[v])), 5)}
        np.save(OUT / f"oof_{v}_{args.folds}.npy", oof[v])
        log(f"== {v}: OOF acc={acc:.5f} macroF1={f1:.5f}  folds={[round(x,5) for x in fold_acc[v]]}")

    if len(variants) > 1:
        base = variants[0]
        for v in variants[1:]:
            d = res[v]["acc"] - res[base]["acc"]
            # 配对折差 + 其标准误
            fd = np.array(fold_acc[v]) - np.array(fold_acc[base])
            se = float(fd.std(ddof=1) / np.sqrt(len(fd)))
            res[f"{v}_minus_{base}"] = {"delta": round(d, 5), "paired_fold_mean": round(float(fd.mean()), 5),
                                        "paired_se": round(se, 5), "t": round(float(fd.mean() / se), 2) if se else None}
            log(f"   Δ({v}-{base}) = {d:+.5f}  配对折 {fd.mean():+.5f} ± {se:.5f} (t={fd.mean()/se if se else 0:.1f})")

    (OUT / f"cv_metrics_{args.folds}.json").write_text(json.dumps(
        {"folds": args.folds, "variants": variants, "result": res,
         "ref_v3_samefolds": {"acc": 0.74370, "folds": [0.74166, 0.74449, 0.74543, 0.74492, 0.74200]},
         "ref_v2_3fold": 0.74152, "lb": {"round1": 0.7242, "v2": 0.7438}}, indent=2, ensure_ascii=False))

    if args.write_sub:
        v = args.write_sub
        # 用与 CV 完全相同的配方，在全量训练集上重算
        if v == "A":
            tr_f, te_f = te_single(A[BASE_COLS], B[BASE_COLS], ytr, GEO)
            it, lr = 200, 0.08
        elif v == "C":
            tr_f, te_f = te_multi(A[V3_COLS + MATCH_KEYS], B[V3_COLS + MATCH_KEYS], ytr, GEO)
            tr_f, te_f = match_stats(tr_f, te_f, ytr, MATCH_KEYS)
            tr_f, te_f = tr_f.drop(columns=MATCH_KEYS), te_f.drop(columns=MATCH_KEYS)
            it, lr = 420, 0.07
        else:
            tr_f, te_f = te_multi(A[B_COLS + MATCH_KEYS], B[B_COLS + MATCH_KEYS], ytr, GEO + INTER_TE)
            tr_f, te_f = match_stats(tr_f, te_f, ytr, MATCH_KEYS)
            tr_f, te_f = tr_f.drop(columns=MATCH_KEYS), te_f.drop(columns=MATCH_KEYS)
            it, lr = 420, 0.07
        m = model(it, lr)
        m.fit(tr_f, ytr)
        pred = m.predict(te_f)
        sub = pd.DataFrame({"building_id": Xte["building_id"].values, "damage_grade": pred.astype(int)})
        sub = sub.set_index("building_id").reindex(fmt["building_id"].values).reset_index()
        assert sub.shape == fmt.shape and sub.notna().all().all(), "格式不对"
        sub.to_csv(OUT / "submission.csv", index=False)
        log(f"wrote {OUT/'submission.csv'} rows={len(sub)} (变体 {v})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
