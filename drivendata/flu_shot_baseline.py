#!/usr/bin/env python3
"""Flu Shot Learning baseline — 两个二分类目标 (h1n1_vaccine, seasonal_vaccine).

方法: 类别特征 one-hot(缺失单列) + 数值特征中位数填充, HistGradientBoostingClassifier。
本地 CV: 5 折 StratifiedKFold, 指标 ROC AUC(两个目标各自算, 再取平均 —— 与榜单一致)。
输出: out/flu-shot-learning/submission.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out" / "flu-shot-learning"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = ["h1n1_vaccine", "seasonal_vaccine"]


def load():
    Xtr = pd.read_csv(DATA / "training_set_features.csv")
    ytr = pd.read_csv(DATA / "training_set_labels.csv")
    Xte = pd.read_csv(DATA / "test_set_features.csv")
    fmt = pd.read_csv(DATA / "submission_format.csv")
    return Xtr, ytr, Xte, fmt


def build_design(Xtr: pd.DataFrame, Xte: pd.DataFrame):
    """one-hot 类别 + 数值原样(树模型能吃 NaN)。"""
    y = None
    # pandas 3.x 用 str dtype（不再是 object）⇒ 用"是否数值"判定类别列
    obj_cols = [c for c in Xtr.columns if not pd.api.types.is_numeric_dtype(Xtr[c])]
    num_cols = [c for c in Xtr.columns if c not in obj_cols and c != "respondent_id"]
    frames_tr, frames_te = [], []
    for c in obj_cols:
        cats = pd.Index(sorted(set(Xtr[c].dropna().unique()) | set(Xte[c].dropna().unique())))
        frames_tr.append(pd.get_dummies(pd.Categorical(Xtr[c], categories=cats), prefix=c, dummy_na=True))
        frames_te.append(pd.get_dummies(pd.Categorical(Xte[c], categories=cats), prefix=c, dummy_na=True))
    for c in num_cols:
        # 数值列 + 缺失指示
        frames_tr.append(Xtr[[c]].astype(float))
        frames_te.append(Xte[[c]].astype(float))
        frames_tr.append(Xtr[c].isna().astype(int).rename(f"{c}__isna"))
        frames_te.append(Xte[c].isna().astype(int).rename(f"{c}__isna"))
    Atr = pd.concat(frames_tr, axis=1).astype(float)
    Ate = pd.concat(frames_te, axis=1).astype(float)
    Ate = Ate[Atr.columns]
    return Atr, Ate


def main() -> int:
    Xtr, ytr, Xte, fmt = load()
    print(f"train={Xtr.shape} test={Xte.shape} fmt={fmt.shape}")
    Atr, Ate = build_design(Xtr, Xte)
    print(f"design matrix: {Atr.shape}")

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = {t: np.zeros(len(Atr)) for t in TARGETS}
    aucs = {}
    for t in TARGETS:
        y = ytr[t].values
        for tr_idx, va_idx in skf.split(Atr, y):
            m = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.08, max_leaf_nodes=31,
                l2_regularization=1.0, random_state=0,
            )
            m.fit(Atr.iloc[tr_idx], y[tr_idx])
            oof[t][va_idx] = m.predict_proba(Atr.iloc[va_idx])[:, 1]
        aucs[t] = float(roc_auc_score(ytr[t].values, oof[t]))
        print(f"  CV AUC {t}: {aucs[t]:.5f}")

    mean_auc = float(np.mean(list(aucs.values())))
    print(f"== CV mean AUC (榜单口径) = {mean_auc:.5f}")

    # 全量拟合 + 预测
    preds = {}
    for t in TARGETS:
        m = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=0,
        )
        m.fit(Atr, ytr[t].values)
        preds[t] = m.predict_proba(Ate)[:, 1]

    sub = pd.DataFrame({
        "respondent_id": Xte["respondent_id"].values,
        "h1n1_vaccine": np.round(preds["h1n1_vaccine"], 5),
        "seasonal_vaccine": np.round(preds["seasonal_vaccine"], 5),
    })
    sub = sub.set_index("respondent_id").reindex(fmt["respondent_id"].values).reset_index()
    assert sub.shape == fmt.shape, (sub.shape, fmt.shape)
    assert sub.notna().all().all()
    sub.to_csv(OUT / "submission.csv", index=False)
    np.save(OUT / "oof_h1n1.npy", oof["h1n1_vaccine"])
    np.save(OUT / "oof_seasonal.npy", oof["seasonal_vaccine"])
    (OUT / "cv_metrics.json").write_text(json.dumps(
        {"cv_auc": aucs, "cv_mean_auc": mean_auc, "model": "HistGradientBoostingClassifier",
         "folds": 3, "design_shape": list(Atr.shape)}, indent=2))
    print(f"wrote {OUT/'submission.csv'} rows={len(sub)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
