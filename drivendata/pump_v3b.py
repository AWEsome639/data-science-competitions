#!/usr/bin/env python3
"""Pump it Up 第三轮 b —— 修 bug 后只跑 V2（有序目标编码）与 V1（one-hot + 丢高基数）。

V0 对照（第一轮配置）在同一套 5 折下已经跑出 **0.79840**（`logs/pump_v3.log`），
而第二轮 v2（普通折内目标编码）在同口径 5 折是 **0.79832** ⇒ **目标编码一分没涨**，
上一轮"CV 0.79421→0.79832"完全是 3 折/5 折不可比造成的假象。

本轮验证：CatBoost 式**有序**目标编码（每行只用随机排列中排在自己前面的同类标签）
与 one-hot+高基数截断，是否能在**同口径**下真的超过 0.79840。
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
OUT = ROOT / "out" / "pump_v3b"
OUT.mkdir(parents=True, exist_ok=True)
PRIOR_W = 20.0
NFOLD = 5
V0_SAME_HARNESS = 0.79840   # 第一轮配置在同一套 5 折下的实测值（logs/pump_v3.log）


def load():
    Xtr = pd.read_csv(DATA / "training_set_values.csv")
    lab = pd.read_csv(DATA / "training_set_labels.csv")
    Xte = pd.read_csv(DATA / "test_set_values.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    cats = sorted(lab["status_group"].unique())
    y = pd.Categorical(lab["status_group"], categories=cats).codes
    return Xtr, y, cats, Xte, fmt


def date_parts(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["date_recorded"], errors="coerce")
    df = df.drop(columns=["date_recorded"]).copy()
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


def ordered_te_train(vals, y, rng):
    n = len(vals)
    perm = rng.permutation(n)
    df = pd.DataFrame({"c": pd.Series(vals).astype(str).values[perm],
                       "y": y[perm].astype(float)})
    g = df.groupby("c", sort=False)["y"]
    cum = g.cumsum().values - df["y"].values
    cnt = g.cumcount().values
    prior = float(y.mean())
    enc = (cum + prior * PRIOR_W) / (cnt + PRIOR_W)
    out = np.empty(n)
    out[perm] = enc
    return out


def full_te(vals_tr, y, vals_other):
    prior = float(y.mean())
    st = pd.DataFrame({"k": pd.Series(vals_tr).astype(str).values, "y": y}).groupby("k")["y"].agg(["mean", "count"])
    sm = (st["mean"] * st["count"] + prior * PRIOR_W) / (st["count"] + PRIOR_W)
    return pd.Series(pd.Series(vals_other).astype(str).values).map(sm).astype(float).fillna(prior).values


def build_v2(Atr_f, Ate_f, y_f, cols, rng):
    keep = [c for c in Atr_f.columns if c not in cols]
    Xtr = Atr_f[keep].astype(float).copy()
    Xte = Ate_f[keep].astype(float).copy()
    for c in cols:
        Xtr[c + "_ote"] = ordered_te_train(Atr_f[c].values, y_f, rng)
        Xte[c + "_ote"] = full_te(Atr_f[c].values, y_f, Ate_f[c].values)
    return Xtr, Xte


def build_v1(Atr, Ate, max_card=25):
    low = [c for c in cat_cols(Atr) if Atr[c].nunique() <= max_card]
    hi = [c for c in cat_cols(Atr) if c not in low]
    ftr, fte = [], []
    for c in low:
        cats = pd.Index(sorted(set(Atr[c].dropna().astype(str)) | set(Ate[c].dropna().astype(str))))
        ftr.append(pd.get_dummies(pd.Categorical(Atr[c].astype(str), categories=cats), prefix=c, dummy_na=True))
        fte.append(pd.get_dummies(pd.Categorical(Ate[c].astype(str), categories=cats), prefix=c, dummy_na=True))
    ntr = Atr[[c for c in Atr.columns if c not in cat_cols(Atr)]].astype(float)
    nte = Ate[[c for c in Atr.columns if c not in cat_cols(Atr)]].astype(float)
    A = pd.concat([ntr] + ftr, axis=1).astype(float)
    B = pd.concat([nte] + fte, axis=1).astype(float)
    return A, B[A.columns], hi


def m_big(iter_=250):
    return HistGradientBoostingClassifier(max_iter=iter_, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def main() -> int:
    t0 = time.time()
    Xtr, y, cats, Xte, fmt = load()
    ids_te = Xte["id"].values
    Atr = date_parts(Xtr.drop(columns=["id"]))
    Ate = date_parts(Xte.drop(columns=["id"]))
    Ate = Ate[Atr.columns]
    cols = cat_cols(Atr)
    skf = StratifiedKFold(n_splits=NFOLD, shuffle=True, random_state=42)
    folds = list(skf.split(Atr, y))
    print(f"train={Atr.shape} test={Ate.shape} classes={cats} V0(同口径)={V0_SAME_HARNESS}", flush=True)

    res, subs = {}, {}

    # ---- V2 有序目标编码 ----
    rng = np.random.default_rng(0)
    oof = np.zeros(len(Atr), dtype=int)
    for k, (ti, vi) in enumerate(folds):
        tr_o, va_o = build_v2(Atr.iloc[ti], Atr.iloc[vi], y[ti], cols, rng)
        m = m_big(); m.fit(tr_o, y[ti]); oof[vi] = m.predict(va_o)
        print(f"  V2 fold{k} acc={accuracy_score(y[vi], oof[vi]):.5f} ({time.time()-t0:.0f}s)", flush=True)
    res["V2_orderedTE"] = float(accuracy_score(y, oof))
    print(f"V2 orderedTE(250) : 5折 acc={res['V2_orderedTE']:.5f}  vs V0={V0_SAME_HARNESS}", flush=True)
    rng2 = np.random.default_rng(1)
    Ftr, Fte = build_v2(Atr, Ate, y, cols, rng2)
    m = m_big(); m.fit(Ftr, y)
    subs["V2"] = m.predict(Fte)
    del Ftr, Fte

    # ---- V1 one-hot + 丢高基数 ----
    Ctr, Cte, hi = build_v1(Atr, Ate)
    print(f"  V1 设计矩阵 {Ctr.shape}（丢掉高基数 {len(hi)} 列）", flush=True)
    oof2 = np.zeros(len(Atr), dtype=int)
    for k, (ti, vi) in enumerate(folds):
        m = m_big(); m.fit(Ctr.iloc[ti], y[ti]); oof2[vi] = m.predict(Ctr.iloc[vi])
        print(f"  V1 fold{k} acc={accuracy_score(y[vi], oof2[vi]):.5f} ({time.time()-t0:.0f}s)", flush=True)
    res["V1_onehot"] = float(accuracy_score(y, oof2))
    m = m_big(); m.fit(Ctr, y)
    subs["V1"] = m.predict(Cte)

    best = max(res, key=res.get)
    print(f"== 同口径最优 = {best} {res[best]:.5f}（V0 对照 {V0_SAME_HARNESS}）", flush=True)
    for k, p in subs.items():
        sub = pd.DataFrame({"id": ids_te, "status_group": [cats[i] for i in p]})
        sub = sub.set_index("id").reindex(fmt["id"].values).reset_index()
        assert sub.shape == fmt.shape and sub.notna().all().all()
        sub.to_csv(OUT / f"submission_{k}.csv", index=False)
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"folds": NFOLD, "V0_round1conf_same_harness": V0_SAME_HARNESS, "results": res,
         "best": best, "round1_lb": 0.8011, "v2_round2_5fold": 0.79832, "v2_round2_lb": 0.7989},
        indent=2, ensure_ascii=False))
    print(f"wrote {OUT}/submission_V2.csv, submission_V1.csv  total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
