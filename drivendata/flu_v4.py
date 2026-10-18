#!/usr/bin/env python3
"""Flu Shot v4：两目标各自 5 折 + 多模型堆叠（HistGB + ExtraTrees + LogReg）—— 拾海 2026-10-06 夜"""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pandas.api.types import is_numeric_dtype

ROOT = Path(__file__).resolve().parents[1]; DC = ROOT/"data"   # ★ 更正：Flu Shot 的数据直接放在 data/ 根下
OUT = ROOT/"out"/"flu_v4"; OUT.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(DC/"training_set_features.csv"); te = pd.read_csv(DC/"test_set_features.csv")
lab = pd.read_csv(DC/"training_set_labels.csv")
tr = tr.merge(lab, on="respondent_id")
TARGETS = ["h1n1_vaccine", "seasonal_vaccine"]

def prep(df):
    X = df.drop(columns=[c for c in ("respondent_id",) + tuple(TARGETS) if c in df.columns])
    return X
Xtr_raw, Xte_raw = prep(tr), prep(te)
Xte_raw = Xte_raw[Xtr_raw.columns]
for c in Xtr_raw.columns:
    if not is_numeric_dtype(Xtr_raw[c]):
        Xtr_raw[c] = Xtr_raw[c].astype("category")
        Xte_raw[c] = pd.Categorical(Xte_raw[c], categories=Xtr_raw[c].cat.categories)
num = [c for c in Xtr_raw.columns if is_numeric_dtype(Xtr_raw[c])]
med = Xtr_raw[num].median()
Xtr_raw[num] = Xtr_raw[num].fillna(med); Xte_raw[num] = Xte_raw[num].fillna(med)
Xtr_d = pd.get_dummies(Xtr_raw, columns=[c for c in Xtr_raw.columns if not is_numeric_dtype(Xtr_raw[c])], dummy_na=True)
Xte_d = pd.get_dummies(Xte_raw, columns=[c for c in Xte_raw.columns if not is_numeric_dtype(Xte_raw[c])], dummy_na=True).reindex(columns=Xtr_d.columns, fill_value=0)
print(f"特征 {Xtr_d.shape} → {Xte_d.shape}", flush=True)

def models():
    return {
        "hist": HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_leaf_nodes=31, random_state=0),
        "et": ExtraTreesClassifier(n_estimators=600, min_samples_leaf=3, n_jobs=-1, random_state=0),
        "lr": None,
    }

oof = {t: {} for t in TARGETS}; test = {t: {} for t in TARGETS}; aucs = {}
for t in TARGETS:
    y = tr[t].values
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for name in models():
        oof[t][name] = np.zeros(len(y)); test[t][name] = np.zeros(len(Xte_d))
    for i1, i2 in skf.split(Xtr_d, y):
        sc = StandardScaler().fit(Xtr_d.iloc[i1][num])
        for name in models():
            if name == "lr":
                m = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(Xtr_d.iloc[i1][num]), y[i1])
                oof[t][name][i2] = m.predict_proba(sc.transform(Xtr_d.iloc[i2][num]))[:, 1]
                test[t][name] += m.predict_proba(sc.transform(Xte_d[num]))[:, 1] / 5
            else:
                m = models()[name].fit(Xtr_d.iloc[i1], y[i1])
                oof[t][name][i2] = m.predict_proba(Xtr_d.iloc[i2])[:, 1]
                test[t][name] += m.predict_proba(Xte_d)[:, 1] / 5
    for name in models():
        aucs[f"{t}__{name}"] = roc_auc_score(y, oof[t][name])
    # 简单等权融合（在 OOF 上比单模型）
    blend = np.mean([oof[t][n] for n in models()], axis=0)
    aucs[f"{t}__blend"] = roc_auc_score(y, blend)
    print(f"  {t}: " + ", ".join(f"{k.split('__')[1]}={v:.5f}" for k, v in aucs.items() if k.startswith(t)), flush=True)

best = {}
for t in TARGETS:
    cand = {n: aucs[f"{t}__{n}"] for n in list(models()) + ["blend"]}
    best[t] = max(cand, key=cand.get)
mean_oof = float(np.mean([aucs[f"{t}__{best[t]}"] for t in TARGETS]))
sub = pd.DataFrame({"respondent_id": te["respondent_id"]})
for t in TARGETS:
    sub[t] = test[t][best[t]] if best[t] != "blend" else np.mean([test[t][n] for n in models()], axis=0)
sub.to_csv(OUT/"submission.csv", index=False)
(OUT/"cv.json").write_text(json.dumps({"aucs": aucs, "best": best, "mean_best_auc": mean_oof,
                                       "v3_mean": 0.86466, "lb_best": 0.8621}, ensure_ascii=False, indent=2))
print(f"★ 两目标最优均值 AUC = {mean_oof:.5f}（v3 0.86466）｜选：{best}", flush=True)
print("→", OUT/"submission.csv", flush=True)
