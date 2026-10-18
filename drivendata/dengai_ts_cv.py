#!/usr/bin/env python3
"""DengAI — 诚实时序 CV 版（第二轮，修第一轮"泄漏 CV"的问题）。

为什么改：第一轮用随机 5 折 KFold 得到 MAE 12.49，榜分 26.75 —— 因为随机折
让"同一场疫情爆发的前后周"同时进训练与验证，CV 严重乐观。DengAI 的 train 与
test 在时间上是**首尾相接**的（sj 1990–2008 → 2008–2013，iq 2000–2010 → 2010–2013），
所以正确的做法是 TimeSeriesSplit（只拿过去预测未来），榜分才是真话。

本脚本产出：
  out/dengai/submission.csv            —— 最终提交（自回归递推预测 test 周）
  out/dengai/cv_metrics.json           —— 诚实 CV：TimeSeriesSplit MAE + 最后留出 MAE
  out/dengai/note.txt                  —— 提交备注
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dengai"
OUT = ROOT / "out" / "dengai"
OUT.mkdir(parents=True, exist_ok=True)

WX = [
    "ndvi_ne", "ndvi_nw", "ndvi_se", "ndvi_sw",
    "precipitation_amt_mm", "reanalysis_air_temp_k", "reanalysis_avg_temp_k",
    "reanalysis_dew_point_temp_k", "reanalysis_max_air_temp_k",
    "reanalysis_min_air_temp_k", "reanalysis_precip_amt_kg_per_m2",
    "reanalysis_relative_humidity_percent", "reanalysis_sat_precip_amt_mm",
    "reanalysis_specific_humidity_g_per_kg", "reanalysis_tdtr_k",
    "station_avg_temp_c", "station_diur_temp_rng_c", "station_max_temp_c",
    "station_min_temp_c", "station_precip_mm",
]
TARGET_LAGS = [1, 2, 3, 4, 5, 8, 12, 26, 52]
WX_LAGS = [1, 2, 3, 4]
KEY = ["city", "year", "weekofyear"]


def impute_weather(df: pd.DataFrame) -> pd.DataFrame:
    """按 city 分组，时间序 interpolate + 前后向填充（天气列 test 里也有，可用）。"""
    df = df.sort_values(["city", "year", "weekofyear"]).reset_index(drop=True)
    g = df.groupby("city", group_keys=False)
    df[WX] = g[WX].apply(lambda d: d.interpolate(limit_direction="both"))
    df[WX] = df.groupby("city", group_keys=False)[WX].apply(
        lambda d: d.ffill().bfill())
    return df.sort_values(["city", "year", "weekofyear"]).reset_index(drop=True)


def build(train: pd.DataFrame, labels: pd.Series, test: pd.DataFrame):
    """把 train/test 拼成一条连续时间线，做滞后与滚动特征。

    返回 (design, y, test_idx, n_train)。
    train 的 total_cases 是**真实值**（训练与递推时用得到）；
    test 段该列为 NaN，递推预测时逐周回填。
    """
    tr = train.copy()
    tr["total_cases"] = labels.values
    tr["_is_test"] = 0
    te = test.copy()
    te["total_cases"] = np.nan
    te["_is_test"] = 1
    df = pd.concat([tr, te], ignore_index=True)
    df = df.sort_values(["city", "year", "weekofyear"]).reset_index(drop=True)
    df = impute_weather(df)

    g = df.groupby("city", group_keys=False)

    # 目标滞后（递推时用预测值回填）
    for lag in TARGET_LAGS:
        df[f"cases_lag{lag}"] = g["total_cases"].shift(lag)
    # 滚动统计：shift(1) 后用**当前已观测**的窗口（不含本周，避免泄漏）
    for w in (3, 4, 8, 12):
        df[f"cases_roll{w}_mean"] = g["total_cases"].apply(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()).reset_index(level=0, drop=True)
        df[f"cases_roll{w}_max"] = g["total_cases"].apply(
            lambda s: s.shift(1).rolling(w, min_periods=1).max()).reset_index(level=0, drop=True)
    df["cases_lag1_diff"] = df["cases_lag1"] - df["cases_lag2"]
    df["cases_lag2_diff"] = df["cases_lag2"] - df["cases_lag3"]
    df["cases_ewm"] = g["total_cases"].apply(
        lambda s: s.shift(1).ewm(span=5, min_periods=1).mean()).reset_index(level=0, drop=True)

    # 天气滞后 + 天气滚动（test 段天气齐全，滞后安全）
    for c in ["station_avg_temp_c", "station_precip_mm", "reanalysis_specific_humidity_g_per_kg",
              "reanalysis_relative_humidity_percent", "precipitation_amt_mm", "ndvi_se"]:
        for lag in WX_LAGS:
            df[f"{c}_lag{lag}"] = g[c].shift(lag)
        df[f"{c}_roll4"] = g[c].apply(
            lambda s: s.shift(1).rolling(4, min_periods=1).mean()).reset_index(level=0, drop=True)
        df[f"{c}_roll12"] = g[c].apply(
            lambda s: s.shift(1).rolling(12, min_periods=1).mean()).reset_index(level=0, drop=True)

    # 目标滞后类特征残留的 NaN（原始序列缺周导致，实测每城恰 1 行）补 0：
    # HistGB 会把 NaN 当缺失分裂，但一旦某折全落在 NaN 上会直接输出 NaN 毒死 CV。
    tgt_cols = [c for c in df.columns if c.startswith("cases_")]
    df[tgt_cols] = df[tgt_cols].fillna(0.0)

    # 季节与趋势
    df["city_code"] = (df["city"] == "sj").astype(int)
    df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
    df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)
    df["doy"] = pd.to_datetime(df["week_start_date"]).dt.dayofyear
    df["t_index"] = df.groupby("city").cumcount()

    design_cols = ([c for c in df.columns if c not in
                    ["city", "week_start_date", "total_cases", "_is_test", "year", "weekofyear", "doy"]])
    df["_row"] = np.arange(len(df))
    # 丢掉"最长的目标滞后都还没有"的训练行（每城头 52 周）——否则树模型吃进 NaN 会输出 NaN。
    # test 段的滞后由 recursive_predict 逐周回填，所以只裁 train 段。
    warm = df.groupby("city").cumcount() >= max(TARGET_LAGS)
    df["_usable"] = ((~df["_is_test"].astype(bool)) & warm).astype(int)
    is_test = df["_is_test"].to_numpy() == 1
    return df, design_cols, is_test


def _np(frame):
    """HistGB 直接吃 pandas DataFrame 在本机 sklearn 1.9.1 + pandas 3.0.6 下
    会产出 NaN 预测（实测），统一转成 float64 ndarray 规避。"""
    return frame.to_numpy(dtype=float)


def make_model(seed=0):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=400, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
        random_state=seed)


def ts_cv(df, cols, is_test, n_splits=5):
    """按 city 各自做 TimeSeriesSplit，取两城样本量加权 MAE（诚实 CV）。"""
    oof = np.full(len(df), np.nan)
    per_city = {}
    for city in ["sj", "iq"]:
        idx = df.index[(df["city"] == city) & (df["_usable"] == 1)].to_numpy()
        X = df.loc[idx, cols]
        y = df.loc[idx, "total_cases"].to_numpy()
        tscv = TimeSeriesSplit(n_splits=n_splits)
        p = np.full(len(idx), np.nan)
        for tr_i, va_i in tscv.split(X):
            m = make_model()
            m.fit(_np(X.iloc[tr_i]), y[tr_i])
            p[va_i] = m.predict(_np(X.iloc[va_i]))
        oof[idx] = p
        # TimeSeriesSplit 的第一折没有验证集（149/78 行留作初始训练），这些位置保持 NaN，
        # 算分时只取真正拿到 OOF 预测的行。
        ok = ~np.isnan(p)
        per_city[city] = float(mean_absolute_error(y[ok], p[ok]))
        print(f"   {city}: OOF {int(ok.sum())}/{len(p)} 行, MAE={per_city[city]:.4f}")
    mask = ~np.isnan(oof)
    overall = float(mean_absolute_error(
        df.loc[mask, "total_cases"].to_numpy(), oof[mask]))
    return overall, per_city, oof


def holdout_eval(df, cols, is_test, frac=0.25):
    """两城各留最后 frac 段做"真未来"留出，报告 MAE。"""
    preds = np.full(len(df), np.nan)
    per_city = {}
    for city in ["sj", "iq"]:
        idx = df.index[(df["city"] == city) & (df["_usable"] == 1)].to_numpy()
        cut = int(len(idx) * (1 - frac))
        tr_i, va_i = idx[:cut], idx[cut:]
        m = make_model()
        m.fit(_np(df.loc[tr_i, cols]), df.loc[tr_i, "total_cases"])
        preds[va_i] = m.predict(_np(df.loc[va_i, cols]))
        per_city[city] = float(mean_absolute_error(
            df.loc[va_i, "total_cases"], preds[va_i]))
    mask = ~np.isnan(preds)
    overall = float(mean_absolute_error(
        df.loc[mask, "total_cases"].to_numpy(), preds[mask]))
    return overall, per_city


def recursive_predict(df, cols, is_test, seed=0, cap=500):
    """自回归递推：预测 test 第一周 → 回填 total_cases → 用它算下一周的滞后。

    只对 test 段递推；每条滞后在**递推时**按已回填的序列重算，避免用到未来。
    """
    df = df.copy()
    test_rows = df.index[is_test].to_numpy()          # 已按 city+时间排好
    tr_idx = df.index[df["_usable"] == 1]
    m = make_model(seed)
    m.fit(_np(df.loc[tr_idx, cols]), df.loc[tr_idx, "total_cases"])

    preds = {}
    for row in test_rows:
        city = df.at[row, "city"]
        hist = df.loc[(df["city"] == city) & (df.index < row), "total_cases"]

        def lag(k):
            return hist.iloc[-k] if len(hist) >= k else np.nan

        for k in TARGET_LAGS:
            df.at[row, f"cases_lag{k}"] = lag(k)
        for w in (3, 4, 8, 12):
            win_m = hist.iloc[-w:] if len(hist) else pd.Series([np.nan])
            win_x = hist.iloc[-w:] if len(hist) else pd.Series([np.nan])
            df.at[row, f"cases_roll{w}_mean"] = np.nanmean(win_m) if len(hist) else np.nan
            df.at[row, f"cases_roll{w}_max"] = np.nanmax(win_x) if len(hist) else np.nan
        df.at[row, "cases_lag1_diff"] = (df.at[row, "cases_lag1"] - df.at[row, "cases_lag2"])
        df.at[row, "cases_lag2_diff"] = (df.at[row, "cases_lag2"] - df.at[row, "cases_lag3"])
        df.at[row, "cases_ewm"] = (hist.ewm(span=5, min_periods=1).mean().iloc[-1]
                                   if len(hist) else np.nan)

        x = df.loc[[row], cols]
        p = float(m.predict(_np(x))[0])
        p = float(np.clip(p, 0, cap))
        preds[row] = p
        df.at[row, "total_cases"] = p
    return df, preds


def main() -> int:
    tr = pd.read_csv(DATA / "dengue_features_train.csv")
    lab = pd.read_csv(DATA / "dengue_labels_train.csv")
    te = pd.read_csv(DATA / "dengue_features_test.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    assert (lab[KEY].values == tr[KEY].values).all(), "labels 与 features 行序不一致"

    df, cols, is_test = build(tr, lab["total_cases"], te)
    print(f"rows={len(df)} train={int((~is_test).sum())} test={int(is_test.sum())} feats={len(cols)}")

    ts_mae, ts_city, _ = ts_cv(df, cols, is_test)
    print(f"== TimeSeriesSplit MAE = {ts_mae:.4f}  per-city {ts_city}")
    ho_mae, ho_city = holdout_eval(df, cols, is_test)
    print(f"== 末段留出(25%) MAE = {ho_mae:.4f}  per-city {ho_city}")

    dfp, preds = recursive_predict(df, cols, is_test)
    pred_series = pd.Series(preds)
    out = df.loc[is_test, KEY].copy()
    out["total_cases"] = np.round(pred_series.reindex(df.index[is_test]).to_numpy())
    out["total_cases"] = out["total_cases"].clip(lower=0).astype(int)

    merged = (fmt[KEY].merge(out, on=KEY, how="left"))
    assert len(merged) == len(fmt) and merged["total_cases"].notna().all()
    merged["total_cases"] = merged["total_cases"].astype(int)
    merged.to_csv(OUT / "submission.csv", index=False)

    metrics = {
        "cv_scheme": "TimeSeriesSplit(n_splits=5) per city (诚实时序 CV)",
        "cv_mae_ts": round(ts_mae, 4),
        "cv_mae_ts_per_city": {k: round(v, 4) for k, v in ts_city.items()},
        "holdout_mae_last25pct": round(ho_mae, 4),
        "holdout_mae_last25pct_per_city": {k: round(v, 4) for k, v in ho_city.items()},
        "model": "HistGradientBoostingRegressor(loss=absolute_error, max_iter=400, lr=0.05)",
        "n_features": len(cols),
        "round1_leaky_cv_mae": 12.487,
        "round1_lb_mae": 26.7524,
    }
    (OUT / "cv_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    note = f"TS-CV honest MAE={ts_mae:.3f} holdout={ho_mae:.3f} (round1 random-KFold was leaky 12.49)"
    (OUT / "note.txt").write_text(note)
    print(f"wrote {OUT/'submission.csv'} rows={len(merged)} note={note}")
    print(merged["total_cases"].describe().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
