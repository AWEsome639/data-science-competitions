#!/usr/bin/env python3
"""Pump 第三轮 c —— 换尺子：**GroupKFold(ward)** 重估 V0 与 V1。

第三轮 b 的教训：同一套**随机** 5 折里 V1（one-hot，CV 0.8059）比 V0（第一轮配置，0.7984）
高 0.0075，可榜分反而从 0.8011 掉到 0.7955。最可能的解释：
随机折会让**同一个 ward/subvillage 的样本**同时出现在训练与验证里 ⇒ 高基数地理列被"记答案"，
而真实测试集是**没见过的地方**。
⇒ 本脚本用 `GroupKFold` 按 `ward` 分组（同 ward 不跨折），这才是"新地方"的口径。
判据：在 GroupKFold 下 V1 是否仍然 ≥ V0；若否，则 V1 的涨幅是随机折的假象（本轮榜分下跌得到解释）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pump"
OUT = ROOT / "out" / "pump_groupkfold"
OUT.mkdir(parents=True, exist_ok=True)


def load():
    Xtr = pd.read_csv(DATA / "training_set_values.csv")
    lab = pd.read_csv(DATA / "training_set_labels.csv")
    y = pd.Categorical(lab["status_group"], categories=sorted(lab["status_group"].unique())).codes
    return Xtr, y


def date_parts(df):
    d = pd.to_datetime(df["date_recorded"], errors="coerce")
    df = df.drop(columns=["date_recorded", "id"]).copy()
    df["rec_year"] = d.dt.year
    df["rec_month"] = d.dt.month
    df["rec_days"] = (d - d.min()).dt.days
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


def build_v0(A):
    A = A.copy()
    for c in A.columns:
        if not pd.api.types.is_numeric_dtype(A[c]):
            A[c] = A[c].astype(str)
            keep = set(A[c].value_counts().index[:200])
            A[c] = A[c].where(A[c].isin(keep), "rare").astype("category")
    return A


def build_v1(A, max_card=25):
    cols = cat_cols(A)
    low = [c for c in cols if A[c].nunique() <= max_card]
    keep_hi = [c for c in cols if c not in low]
    X = A[[c for c in A.columns if c not in cols]].astype(float).copy()
    for c in low:
        cats = pd.Index(sorted(A[c].dropna().astype(str).unique()))
        X = pd.concat([X, pd.get_dummies(pd.Categorical(A[c].astype(str), categories=cats),
                                         prefix=c, dummy_na=True).astype(float)], axis=1)
    return X, keep_hi


def main() -> int:
    t0 = time.time()
    X, y = load()
    A = date_parts(X)
    groups = A["ward"].astype(str).values
    print(f"train={A.shape} wards={len(set(groups))}", flush=True)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(A, y, groups))

    B0 = build_v0(A)
    C1, dropped = build_v1(A)
    print(f"V0 设计 {B0.shape} | V1 设计 {C1.shape} 丢掉 {len(dropped)} 列高基数", flush=True)

    m0 = lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                                categorical_features="from_dtype", random_state=0)
    m1 = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=63,
                                                min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    res = {}
    for name, D, mk in (("V0_round1conf", B0, m0), ("V1_onehot", C1, m1)):
        oof = np.zeros(len(A), dtype=int)
        for k, (ti, vi) in enumerate(folds):
            m = mk(); m.fit(D.iloc[ti], y[ti]); oof[vi] = m.predict(D.iloc[vi])
            print(f"  {name} gfold{k} acc={accuracy_score(y[vi], oof[vi]):.5f} ({time.time()-t0:.0f}s)", flush=True)
        res[name] = float(accuracy_score(y, oof))
        print(f"{name}: **GroupKFold(ward)** acc={res[name]:.5f}", flush=True)

    print("\n== 两把尺子对照 ==")
    print(f"  随机 5 折： V0 0.79840 ｜ V1 0.80589（V1 高 0.0075）→ 实际榜分 V1 反而低 0.0056")
    print(f"  GroupKFold：V0 {res['V0_round1conf']:.5f} ｜ V1 {res['V1_onehot']:.5f}"
          f"（差 {res['V1_onehot']-res['V0_round1conf']:+.5f}）")
    (OUT / "groupkfold.json").write_text(json.dumps(
        {"groupkfold": res, "random5fold": {"V0": 0.7984, "V1": 0.80589},
         "lb": {"V0_round1": 0.8011, "V1": 0.7955}}, indent=2, ensure_ascii=False))
    print(f"wrote {OUT/'groupkfold.json'}  total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
