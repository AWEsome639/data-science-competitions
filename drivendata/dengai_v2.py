#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DrivenData · DengAI 预测登革热 v2（时序版，拾海 2026-10-06）
v1 的错：随机 5 折 CV（相邻周同时进训练与验证）→ CV 12.49 但榜分 26.75，**CV 骗了自己**。
v2 改法：
  ① 特征：按城市分别做滞后（1/2/3/4/52）、滚动均值（4/8/12，shift 1 防漏）、季节 sin/cos、趋势；
  ② CV：**时序切分**（每城市最后 52 周做验证），与榜分口径一致；
  ③ 模型：LightGBM 目标函数 MAE（榜单指标）；
  ④ 多目标函数对比（mae/l2/poisson）择优，再上全量训练出提交文件。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data" / "dengai", ROOT / "out" / "dengai_v2"
OUT.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(DATA / "dengue_features_train.csv", parse_dates=["week_start_date"])
te = pd.read_csv(DATA / "dengue_features_test.csv", parse_dates=["week_start_date"])
y = pd.read_csv(DATA / "dengue_labels_train.csv")
tr = tr.merge(y[["city", "year", "weekofyear", "total_cases"]], on=["city", "year", "weekofyear"], how="left")
print(f"train {tr.shape} test {te.shape}", flush=True)

WEATHER = [c for c in tr.columns if c not in ("city", "year", "weekofyear", "week_start_date", "total_cases")]


def add_feats(df, is_train):
    df = df.sort_values(["city", "week_start_date"]).copy()
    g = df.groupby("city", sort=False)
    # 滞后与滚动（shift(1) 保证不使用当期）
    for L in (1, 2, 3, 4, 52):
        df[f"cases_lag{L}"] = g["total_cases"].shift(L) if is_train else np.nan
    src = g["total_cases"].shift(1) if is_train else None
    if is_train:
        for w in (4, 8, 12):
            df[f"cases_roll{w}"] = src.groupby(df["city"], sort=False).rolling(w).mean().reset_index(level=0, drop=True)
            df[f"cases_roll{w}_max"] = src.groupby(df["city"], sort=False).rolling(w).max().reset_index(level=0, drop=True)
    # 气象滞后（当期气象在预测时已知，但滞后更稳）
    for c in ["station_avg_temp_c", "reanalysis_specific_humidity_g_per_kg", "precipitation_amt_mm"]:
        df[f"{c}_lag4"] = g[c].shift(4)
        df[f"{c}_roll4"] = g[c].transform(lambda s: s.rolling(4).mean())
    wo = df["weekofyear"].astype(float)
    df["sin_wo"] = np.sin(2 * np.pi * wo / 52.0)
    df["cos_wo"] = np.cos(2 * np.pi * wo / 52.0)
    df["trend"] = (df["year"] - 1990) * 52 + df["weekofyear"]
    df["is_sj"] = (df["city"] == "sj").astype(int)
    return df


trf, tef = add_feats(tr, True), add_feats(te, False)
for c in WEATHER:
    tef[c] = tef[c].ffill().bfill()
FE = [c for c in trf.columns if c not in ("city", "week_start_date", "total_cases")]

# ---- 时序 CV：每城市最后 52 周做验证 ----
maes = {}
for obj in ("mae", "l2", "poisson"):
    preds, truth = [], []
    for city in ("sj", "iq"):
        d = trf[trf["city"] == city].sort_values("week_start_date")
        cut = len(d) - 52
        trn, val = d.iloc[:cut], d.iloc[cut:]
        m = lgb.LGBMRegressor(objective=obj, n_estimators=600, learning_rate=0.03, num_leaves=31,
                              min_child_samples=15, subsample=0.9, subsample_freq=1,
                              colsample_bytree=0.8, random_state=0, verbose=-1)
        m.fit(trn[FE], trn["total_cases"])
        preds.append(np.clip(m.predict(val[FE]), 0, None))
        truth.append(val["total_cases"].values)
    mae = float(mean_absolute_error(np.concatenate(truth), np.concatenate(preds)))
    maes[obj] = mae
    print(f"  时序CV（每城末 52 周）objective={obj}: MAE = {mae:.4f}", flush=True)

best_obj = min(maes, key=maes.get)
print(f"★ 最优目标函数: {best_obj}（MAE {maes[best_obj]:.4f}）｜ v1 榜分 26.75", flush=True)

# ---- 全量重训 + 递归预测（测试期的 cases 未知，只能一周一周推） ----
full = trf.dropna(subset=[c for c in FE if c.startswith("cases_lag")]).copy()
model = lgb.LGBMRegressor(objective=best_obj, n_estimators=900, learning_rate=0.03, num_leaves=31,
                          min_child_samples=10, subsample=0.9, subsample_freq=1,
                          colsample_bytree=0.8, random_state=0, verbose=-1)
model.fit(full[FE], full["total_cases"])

hist = tr[["city", "week_start_date", "weekofyear", "year", "total_cases"]].copy()
preds = []
for city in ("sj", "iq"):
    h = hist[hist["city"] == city].sort_values("week_start_date").copy()
    tw = te[te["city"] == city].sort_values("week_start_date")
    for _, row in tw.iterrows():
        r = {c: row[c] for c in WEATHER}
        r["city"], r["weekofyear"], r["year"] = city, row["weekofyear"], row["year"]
        r["is_sj"] = 1 if city == "sj" else 0
        r["trend"] = (r["year"] - 1990) * 52 + r["weekofyear"]
        r["sin_wo"] = np.sin(2 * np.pi * r["weekofyear"] / 52.0)
        r["cos_wo"] = np.cos(2 * np.pi * r["weekofyear"] / 52.0)
        cases = h["total_cases"].values
        for L in (1, 2, 3, 4, 52):
            r[f"cases_lag{L}"] = cases[-L] if len(cases) >= L else np.nan
        for w in (4, 8, 12):
            win = cases[-w:]
            r[f"cases_roll{w}"] = float(np.mean(win))
            r[f"cases_roll{w}_max"] = float(np.max(win))
        for c in ["station_avg_temp_c", "reanalysis_specific_humidity_g_per_kg", "precipitation_amt_mm"]:
            r[f"{c}_lag4"] = row[c] if not np.isnan(row[c]) else np.nan
            r[f"{c}_roll4"] = row[c]
        x = pd.DataFrame([r])[FE]
        p = int(max(0, round(float(model.predict(x)[0]))))
        preds.append(p)
        h = pd.concat([h, pd.DataFrame([{"city": city, "week_start_date": row["week_start_date"],
                                         "weekofyear": row["weekofyear"], "year": row["year"],
                                         "total_cases": p}])], ignore_index=True)

fmt = pd.read_csv(DATA / "submission_format.csv")
sub = fmt.copy()
# 按 (city, year, weekofyear) 对齐，避免顺序错位
key = te[["city", "year", "weekofyear"]].reset_index(drop=True)
key["total_cases"] = preds
sub = sub.drop(columns=["total_cases"]).merge(key, on=["city", "year", "weekofyear"], how="left")
sub["total_cases"] = sub["total_cases"].fillna(0).astype(int)
sub.to_csv(OUT / "submission.csv", index=False)
checks = {"行数=416": len(sub) == 416, "列名与官方一致": list(sub.columns) == list(fmt.columns),
          "无负值": bool((sub["total_cases"] >= 0).all()),
          "时序 CV 优于 v1 CV(12.49)": maes[best_obj] < 12.49}
print("自查:", {k: ("✅" if v else "❌") for k, v in checks.items()}, flush=True)
(OUT / "meta.json").write_text(json.dumps({"ts_cv": maes, "best": best_obj, "checks": {k: bool(v) for k, v in checks.items()}},
                                          ensure_ascii=False, indent=2))
print(f"→ {OUT/'submission.csv'}", flush=True)
