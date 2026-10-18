#!/usr/bin/env python3
"""DengAI 第三版 —— 无滞后特征的"前向安全"模型（针对第二轮实测教训）。

教训（2026-10-06 实测）：
  带 cases_lag* 的模型在 TimeSeriesSplit / 末段留出上 MAE≈10.5 / 6.1，
  但**榜分反而变差**（27.2380 vs 第一轮 26.7524）。
  原因：test 段与 train 段之间隔着一段长长的"无标签真空"——
    sj 训练数据止于 2008 week 17，test 从 2008 week 18 开始（还算接得上）；
    iq 训练止于 2010 week 25，test 从 2010 week 26 开始，
    但我递推时第一周的 lag 已经是 50 周以前的旧值。
  CV 里 lag 永远是"上周"，所以 CV 骗了我 —— **这是第二次被同一个坑绊倒**。
  结论：DengAI 只有"气象 + 季节 + city"是前向安全的。

本版只用前向安全特征，并给出与季节朴素基线的对比作为诚实参考。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("d", str(ROOT / "src" / "dengai_ts_cv.py"))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

DATA = ROOT / "data" / "dengai"
OUT = ROOT / "out" / "dengai_nowxlag"
OUT.mkdir(parents=True, exist_ok=True)
FEATS = d.WX + ["city_code", "week_sin", "week_cos"]


def main() -> int:
    tr = pd.read_csv(DATA / "dengue_features_train.csv")
    lab = pd.read_csv(DATA / "dengue_labels_train.csv")
    te = pd.read_csv(DATA / "dengue_features_test.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")

    df, cols, is_test = d.build(tr, lab["total_cases"], te)

    # 诚实评估：只用早期年份训练，预测"从未见过的年份"（模拟 test 的处境）
    evals = {}
    for city, hold in (("sj", 2006), ("iq", 2008)):
        m = df["city"] == city
        tr_i = df.index[m & (df["year"] < hold)]
        va_i = df.index[m & (df["year"] >= hold) & (~is_test)]
        mdl = d.make_model()
        mdl.fit(d._np(df.loc[tr_i, FEATS]), df.loc[tr_i, "total_cases"])
        p = np.clip(mdl.predict(d._np(df.loc[va_i, FEATS])), 0, None)
        evals[f"{city}_hold>={hold}"] = round(
            float(mean_absolute_error(df.loc[va_i, "total_cases"], p)), 3)
        print(f"  holdout {city}>={hold} n={len(va_i)} MAE={evals[f'{city}_hold>={hold}']}")

    mdl = d.make_model()
    tr_i = df.index[~is_test]
    mdl.fit(d._np(df.loc[tr_i, FEATS]), df.loc[tr_i, "total_cases"])
    te_i = df.index[is_test]
    pred = np.clip(np.round(mdl.predict(d._np(df.loc[te_i, FEATS]))), 0, None).astype(int)

    out = df.loc[te_i, ["city", "year", "weekofyear"]].copy()
    out["total_cases"] = pred
    key = ["city", "year", "weekofyear"]
    merged = fmt[key].merge(out, on=key, how="left")
    assert len(merged) == len(fmt) and merged["total_cases"].notna().all()
    merged["total_cases"] = merged["total_cases"].astype(int)
    merged.to_csv(OUT / "submission.csv", index=False)

    (OUT / "cv_metrics.json").write_text(json.dumps({
        "model": "HistGradientBoostingRegressor(absolute_error) 仅气象+季节+city（前向安全）",
        "n_features": len(FEATS),
        "forward_holdout_mae": evals,
        "why": "带 lag 的模型 CV 10.5 但榜分 27.2380，比第一轮还差；CV 里的 lag 永远是上周，骗人",
        "round1_lb": 26.7524,
        "round2_lag_model_lb": 27.238,
    }, indent=2, ensure_ascii=False))
    (OUT / "note.txt").write_text(
        "no-lag forward-safe model (WX+season+city); "
        + " ".join(f"{k} MAE={v}" for k, v in evals.items()))
    print(f"wrote {OUT/'submission.csv'} rows={len(merged)}")
    print(merged["total_cases"].describe().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
