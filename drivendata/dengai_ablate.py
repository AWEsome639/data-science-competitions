#!/usr/bin/env python3
"""DengAI —— 特征消融：到底哪些特征让时序 CV 变好/变坏。

同样的 TimeSeriesSplit(5) + 末段 25% 留出，比四组特征：
  A 只气象+季节+city（无滞后）
  B A + 目标滞后 + 滚动
  C B + 天气滞后/滚动
  D 同 C 但预测取对数（log1p 目标）
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
spec = importlib.util.spec_from_file_location("d", "src/dengai_ts_cv.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit


def evaluate(df, cols, is_test, label, log_target=False):
    res = {}
    for city in ["sj", "iq"]:
        idx = df.index[(df["city"] == city) & (df["_usable"] == 1)].to_numpy()
        X = d._np(df.loc[idx, cols])
        y = df.loc[idx, "total_cases"].to_numpy().astype(float)
        yt = np.log1p(y) if log_target else y

        p = np.full(len(idx), np.nan)
        for tr_i, va_i in TimeSeriesSplit(n_splits=5).split(X):
            m = d.make_model()
            m.fit(X[tr_i], yt[tr_i])
            pr = m.predict(X[va_i])
            p[va_i] = np.expm1(pr) if log_target else pr
        ok = ~np.isnan(p)
        res[city + "_ts"] = float(mean_absolute_error(y[ok], np.clip(p[ok], 0, None)))

        cut = int(len(idx) * 0.75)
        tr_i, va_i = idx[:cut], idx[cut:]
        m = d.make_model()
        ytr = df.loc[tr_i, "total_cases"].to_numpy().astype(float)
        m.fit(d._np(df.loc[tr_i, cols]), np.log1p(ytr) if log_target else ytr)
        pr = m.predict(d._np(df.loc[va_i, cols]))
        pr = np.expm1(pr) if log_target else pr
        res[city + "_ho"] = float(mean_absolute_error(
            df.loc[va_i, "total_cases"].to_numpy(), np.clip(pr, 0, None)))

    ts = (res["sj_ts"] * 884 + res["iq_ts"] * 468) / (884 + 468)
    ho = (res["sj_ho"] * 221 + res["iq_ho"] * 117) / (221 + 117)
    print(f"{label:34s} TS={ts:7.3f} (sj {res['sj_ts']:6.2f} / iq {res['iq_ts']:5.2f})"
          f"  HO={ho:7.3f} (sj {res['sj_ho']:6.2f} / iq {res['iq_ho']:5.2f})", flush=True)
    return dict(label=label, ts=ts, ho=ho, **res)


def main():
    tr = pd.read_csv("data/dengai/dengue_features_train.csv")
    lab = pd.read_csv("data/dengai/dengue_labels_train.csv")
    te = pd.read_csv("data/dengai/dengue_features_test.csv")
    df, cols, is_test = d.build(tr, lab["total_cases"], te)

    weather = [c for c in d.WX]
    season = ["city_code", "week_sin", "week_cos", "t_index"]
    wx_lag = [c for c in cols if any(c.startswith(w) for w in d.WX) ]
    tgt = [c for c in cols if c.startswith("cases_")]

    out = []
    out.append(evaluate(df, weather + season, is_test, "A 气象+季节 无滞后"))
    out.append(evaluate(df, weather + season + tgt, is_test, "B A+目标滞后滚动"))
    out.append(evaluate(df, weather + season + tgt + wx_lag, is_test, "C B+天气滞后滚动"))
    out.append(evaluate(df, weather + season + tgt, is_test, "B-log 目标取 log1p", log_target=True))
    out.append(evaluate(df, weather + season + tgt + wx_lag, is_test, "C-log 目标取 log1p", log_target=True))
    print()
    best = min(out, key=lambda r: r["ts"])
    print("TS 最优:", best["label"], round(best["ts"], 3))


if __name__ == "__main__":
    main()
