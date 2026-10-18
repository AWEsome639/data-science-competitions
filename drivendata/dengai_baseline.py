#!/usr/bin/env python3
"""DengAI baseline — 回归预测每周登革热病例数，榜单指标 = MAE（越小越好）。

方法: 数值气象特征 + city 编码 + 年/周，HistGradientBoostingRegressor(loss="absolute_error")。
本地 CV: 5 折 KFold, 指标 MAE。
输出: out/dengai/submission.csv（city,year,weekofyear,total_cases 整数）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dengai"
OUT = ROOT / "out" / "dengai"
OUT.mkdir(parents=True, exist_ok=True)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["city_code"] = (df["city"] == "sj").astype(int)
    df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52.0)
    df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52.0)
    df = df.drop(columns=["city", "week_start_date"], errors="ignore")
    return df


def main() -> int:
    Xtr = pd.read_csv(DATA / "dengue_features_train.csv")
    ytr = pd.read_csv(DATA / "dengue_labels_train.csv")["total_cases"].values
    Xte = pd.read_csv(DATA / "dengue_features_test.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    keys = Xte[["city", "year", "weekofyear"]].copy()
    Atr, Ate = prep(Xtr), prep(Xte)
    Ate = Ate[Atr.columns]
    print(f"train={Atr.shape} test={Ate.shape}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(Atr))
    for tr_idx, va_idx in kf.split(Atr):
        m = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.06,
            max_leaf_nodes=31, random_state=0)
        m.fit(Atr.iloc[tr_idx], ytr[tr_idx])
        oof[va_idx] = m.predict(Atr.iloc[va_idx])
    mae = float(mean_absolute_error(ytr, oof))
    print(f"== CV MAE = {mae:.5f}")

    m = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=200, learning_rate=0.06,
        max_leaf_nodes=31, random_state=0)
    m.fit(Atr, ytr)
    pred = np.clip(np.round(m.predict(Ate)), 0, None).astype(int)

    sub = keys.copy()
    sub["total_cases"] = pred
    sub = sub.set_index(["city", "year", "weekofyear"]).reindex(
        fmt.set_index(["city", "year", "weekofyear"]).index).reset_index()
    assert sub.shape == fmt.shape, (sub.shape, fmt.shape)
    assert sub.notna().all().all()
    sub.to_csv(OUT / "submission.csv", index=False)
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"cv_mae": mae, "model": "HistGradientBoostingRegressor(absolute_error)",
         "folds": 5, "design_shape": list(Atr.shape)}, indent=2))
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
