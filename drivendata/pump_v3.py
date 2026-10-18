#!/usr/bin/env python3
"""Pump it Up 第三轮 —— 换思路：有序目标编码（CatBoost 风格）vs one-hot + 高基数截断。

上一轮的教训：v2 用"折内普通目标编码"，本地 5 折 CV 0.79832 比第一轮 3 折 0.79421 高，
**榜分反而从 0.8011 掉到 0.7989**（3 折/5 折的 CV 数字本来也不可比）。

本轮规矩：**同一套 5 折（random_state=42）跑所有变体**，只认同口径下的配对比较。
  V0 对照 = 第一轮配置（top-200 类 + rare，HistGB iter100）
  V1      = one-hot（<25 类）+ 高基数整列丢弃，HistGB iter300
  V2      = **有序目标编码**（每列随机排列上的前缀均值，无自身标签泄漏；验证/测试用全训练折均值平滑）+ iter300
最优变体（按同口径 5 折 CV）在全量训练集上重训并出 submission.csv。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pump"
OUT = ROOT / "out" / "pump_v3"
OUT.mkdir(parents=True, exist_ok=True)
PRIOR_W = 20.0
NFOLD = 5


def load():
    Xtr = pd.read_csv(DATA / "training_set_values.csv")
    lab = pd.read_csv(DATA / "training_set_labels.csv")
    Xte = pd.read_csv(DATA / "test_set_values.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    return Xtr, lab["status_group"].values, Xte, fmt


def date_parts(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["date_recorded"], errors="coerce")
    df = df.drop(columns=["date_recorded"]).copy()
    df["rec_year"] = d.dt.year
    df["rec_month"] = d.dt.month
    df["rec_days"] = (d - d.min()).dt.days
    # 0 值在 Pump 里普遍代表"没记录"
    for c in ["amount_tsh", "gps_height", "population", "longitude", "latitude", "num_private"]:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)
    if "construction_year" in df.columns:
        df["construction_year"] = df["construction_year"].replace(0, np.nan)
        df["age"] = df["rec_year"] - df["construction_year"]
    return df


def cat_cols(df):
    return [c for c in df.columns
            if (not pd.api.types.is_numeric_dtype(df[c])) or c in ("region_code", "district_code")]


# ---------------- V0 对照：top-200 类 + rare，HistGB 原生类别 ----------------
def build_v0(Atr, Ate):
    out_tr, out_te = Atr.copy(), Ate.copy()
    for c in out_tr.columns:
        if not pd.api.types.is_numeric_dtype(out_tr[c]):
            out_tr[c] = out_tr[c].astype(str)
            out_te[c] = out_te[c].astype(str)
            vc = out_tr[c].value_counts()
            keep = set(vc.index[:200])
            out_tr[c] = out_tr[c].where(out_tr[c].isin(keep), "rare").astype("category")
            out_te[c] = out_te[c].where(out_te[c].isin(keep), "rare").astype("category")
        elif out_tr[c].dtype == object:
            pass
    # 让 te 的类别集合与 tr 对齐
    for c in out_tr.columns:
        if str(out_tr[c].dtype) == "category":
            out_te[c] = pd.Categorical(out_te[c], categories=out_tr[c].cat.categories)
    return out_tr, out_te


# ---------------- V1: one-hot 低基数 + 丢高基数 ----------------
def build_v1(Atr, Ate, max_card=25):
    low = [c for c in cat_cols(Atr) if Atr[c].nunique() <= max_card]
    Xtr = Atr.drop(columns=[c for c in cat_cols(Atr) if c not in low])
    Xte = Ate.drop(columns=[c for c in cat_cols(Ate) if c not in low])
    parts_tr, parts_te = [], []
    for c in low:
        cats = pd.Index(sorted(set(Atr[c].dropna().astype(str)) | set(Ate[c].dropna().astype(str))))
        parts_tr.append(pd.get_dummies(pd.Categorical(Atr[c].astype(str), categories=cats), prefix=c, dummy_na=True))
        parts_te.append(pd.get_dummies(pd.Categorical(Ate[c].astype(str), categories=cats), prefix=c, dummy_na=True))
    num_tr = Xtr[[c for c in Xtr.columns if c not in low]].astype(float)
    num_te = Xte[[c for c in Xte.columns if c not in low]].astype(float)
    A = pd.concat([num_tr] + parts_tr, axis=1).astype(float)
    B = pd.concat([num_te] + parts_te, axis=1).astype(float)
    return A, B[ A.columns ]


# ---------------- V2: 有序目标编码 ----------------
def ordered_te_train(vals: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    """CatBoost 式有序目标编码：按随机排列，逐行用"排在它前面的同类样本"的均值。"""
    n = len(vals)
    perm = rng.permutation(n)
    s = pd.Series(vals[perm])
    df = pd.DataFrame({"c": s.values, "y": y[perm].astype(float)})
    g = df.groupby("c", sort=False)["y"]
    cum = g.cumsum().values - df["y"].values
    cnt = g.cumcount().values
    prior = float(y.mean())
    enc = (cum + prior * PRIOR_W) / (cnt + PRIOR_W)
    out = np.empty(n)
    out[perm] = enc
    return out


def full_te(vals_tr, y, vals_other, n_classes=3):
    """验证/测试映射：用训练折全部标签的平滑类别均值（多类各一列）。"""
    prior = np.array([float(np.mean(y == k)) for k in range(n_classes)])
    st = pd.DataFrame({"k": vals_tr, "y": y}).groupby("k")["y"].agg(["mean", "count"])
    sm = (st["mean"] * st["count"] + prior.mean() * PRIOR_W) / (st["count"] + PRIOR_W)
    return pd.Series(vals_other).map(sm).astype(float).fillna(prior.mean()).values


def build_v2_fold(Atr_f, Ate_f, y_f, cols, rng):
    Xtr = Atr_f[[c for c in Atr_f.columns if c not in cols]].copy()
    Xte = Ate_f[[c for c in Atr_f.columns if c not in cols]].copy()
    for c in cols:
        Xtr[c + "_ote"] = ordered_te_train(Atr_f[c].astype(str).values, y_f, rng)
        Xte[c + "_ote"] = full_te(Atr_f[c].astype(str).values, y_f, Ate_f[c].astype(str).values)
    return Xtr.astype(float), Xte.astype(float)


def m_v0():
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                          categorical_features="from_dtype", random_state=0)


def m_big():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def main() -> int:
    t0 = time.time()
    Xtr, y, Xte, fmt = load()
    ids_te = Xte["id"].values
    Atr = date_parts(Xtr.drop(columns=["id"]))
    Ate = date_parts(Xte.drop(columns=["id"]))
    Ate = Ate[Atr.columns]
    cols = cat_cols(Atr)
    print(f"train={Atr.shape} test={Ate.shape} cat_cols={len(cols)}", flush=True)
    print("  基数:", {c: int(Atr[c].nunique()) for c in cols}, flush=True)

    skf = StratifiedKFold(n_splits=NFOLD, shuffle=True, random_state=42)
    folds = list(skf.split(Atr, y))

    results, oofs = {}, {}

    # ---- V0 对照 ----
    Btr, Bte = build_v0(Atr, Ate)
    oof = np.empty(len(Atr), dtype=object)
    for k, (ti, vi) in enumerate(folds):
        m = m_v0(); m.fit(Btr.iloc[ti], y[ti]); oof[vi] = m.predict(Btr.iloc[vi])
    results["V0_round1conf"] = float(accuracy_score(y, oof)); oofs["V0"] = oof
    print(f"V0 top200+rare iter100 : 5折 acc={results['V0_round1conf']:.5f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- V2 有序目标编码 ----
    rng = np.random.default_rng(0)
    oof = np.empty(len(Atr), dtype=object)
    for k, (ti, vi) in enumerate(folds):
        tr_o, va_o = build_v2_fold(Atr.iloc[ti], Atr.iloc[vi], y[ti], cols, rng)
        m = m_big(); m.fit(tr_o, y[ti]); oof[vi] = m.predict(va_o)
        print(f"   V2 fold{k} acc={accuracy_score(y[vi], oof[vi]):.5f} ({time.time()-t0:.0f}s)", flush=True)
    results["V2_orderedTE"] = float(accuracy_score(y, oof)); oofs["V2"] = oof
    print(f"V2 orderedTE iter300    : 5折 acc={results['V2_orderedTE']:.5f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- V1 one-hot + 丢高基数 ----
    Ctr, Cte = build_v1(Atr, Ate)
    oof = np.empty(len(Atr), dtype=object)
    for k, (ti, vi) in enumerate(folds):
        m = m_big(); m.fit(Ctr.iloc[ti], y[ti]); oof[vi] = m.predict(Ctr.iloc[vi])
    results["V1_onehot"] = float(accuracy_score(y, oof)); oofs["V1"] = oof
    print(f"V1 onehot iter300       : 5折 acc={results['V1_onehot']:.5f} ({Ctr.shape[1]} 列) ({time.time()-t0:.0f}s)", flush=True)

    best = max(results, key=results.get)
    print(f"== 同口径最优 = {best} acc={results[best]:.5f}（第一轮 3 折 0.79421 / 榜 0.8011；v2 5 折 0.79832 / 榜 0.7989）", flush=True)

    # ---- 用最优变体在全量上重训出提交 ----
    if best == "V2_orderedTE":
        rng2 = np.random.default_rng(1)
        Ftr, Fte = build_v2_fold(Atr, Ate, y, cols, rng2)
    elif best == "V1_onehot":
        Ftr, Fte = Ctr, Cte
    else:
        Ftr, Fte = Btr, Bte
    m = m_v0() if best == "V0_round1conf" else m_big()
    m.fit(Ftr, y)
    pred = m.predict(Fte)
    sub = pd.DataFrame({"id": ids_te, "status_group": pred})
    sub = sub.set_index("id").reindex(fmt["id"].values).reset_index()
    assert sub.shape == fmt.shape and sub.notna().all().all(), "格式不对"
    sub.to_csv(OUT / "submission.csv", index=False)
    np.save(OUT / "oof_v0.npy", oofs["V0"].astype(str))
    np.save(OUT / "oof_v2.npy", oofs["V2"].astype(str))
    np.save(OUT / "oof_v1.npy", oofs["V1"].astype(str))
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"folds": NFOLD, "same_harness_5fold": results, "best": best,
         "round1_3fold": 0.79421, "round1_lb": 0.8011, "v2_5fold": 0.79832, "v2_lb": 0.7989},
        indent=2, ensure_ascii=False))
    (OUT / "note.txt").write_text(f"v3 {best} 5foldacc={results[best]:.4f}")
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)} total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
