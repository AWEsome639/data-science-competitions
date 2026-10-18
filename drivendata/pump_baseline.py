#!/usr/bin/env python3
"""Pump it Up baseline — 3 类分类 (status_group)，榜单指标 = 分类准确率。

方法: 非数值列转 pandas category（HistGB 原生类别支持）+ 数值列原样，
      date_recorded 转成年/月数值, 丢掉 id。
本地 CV: 3 折 StratifiedKFold, accuracy。
输出: out/pump/submission.csv（id,status_group）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pump"
OUT = ROOT / "out" / "pump"
OUT.mkdir(parents=True, exist_ok=True)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date_recorded" in df.columns:
        d = pd.to_datetime(df["date_recorded"], errors="coerce")
        df["rec_year"] = d.dt.year
        df["rec_month"] = d.dt.month
        df = df.drop(columns=["date_recorded"])
    df = df.drop(columns=[c for c in ["id"] if c in df.columns])
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            # HistGB 原生类别支持上限 255 类 ⇒ 高频 200 类之外归为 "rare"
            df[c] = df[c].astype(str)
            vc = df[c].value_counts()
            keep = set(vc.index[:200])
            df[c] = df[c].where(df[c].isin(keep), "rare").astype("category")
    return df


def main() -> int:
    Xtr = pd.read_csv(DATA / "training_set_values.csv")
    lab = pd.read_csv(DATA / "training_set_labels.csv")
    Xte = pd.read_csv(DATA / "test_set_values.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    y = lab["status_group"].values
    ids = Xte["id"].values
    Atr, Ate = prep(Xtr), prep(Xte)
    Ate = Ate[Atr.columns]
    print(f"train={Atr.shape} test={Ate.shape}")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.empty(len(Atr), dtype=object)
    for tr_idx, va_idx in skf.split(Atr, y):
        m = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
            categorical_features="from_dtype", random_state=0)
        m.fit(Atr.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = m.predict(Atr.iloc[va_idx])
    acc = float(accuracy_score(y, oof))
    print(f"== CV accuracy = {acc:.5f}")

    m = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
        categorical_features="from_dtype", random_state=0)
    m.fit(Atr, y)
    pred = m.predict(Ate)

    sub = pd.DataFrame({"id": ids, "status_group": pred})
    sub = sub.set_index("id").reindex(fmt["id"].values).reset_index()
    assert sub.shape == fmt.shape and sub.notna().all().all()
    sub.to_csv(OUT / "submission.csv", index=False)
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"cv_accuracy": acc, "model": "HistGradientBoostingClassifier(multiclass)",
         "folds": 3, "design_shape": list(Atr.shape)}, indent=2))
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
