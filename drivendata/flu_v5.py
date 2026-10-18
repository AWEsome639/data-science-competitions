#!/usr/bin/env python3
"""Flu Shot v5：**先用 OOF 量出融合权重，再生成提交** —— 拾海 2026-10-07 夜
v3（单 HistGB 调参版）CV 0.86466 / v4（三模型融合）0.85040，都只是"模型内部 CV"，没存 OOF ⇒ 无法判融合。
本版：同一批 5 折，同时产 v3 式与 v4 式的 OOF，在 OOF 上网格搜权重，最后按最优权重出提交。
"""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from pandas.api.types import is_numeric_dtype

ROOT = Path(__file__).resolve().parents[1]; DC = ROOT/"data"
OUT = ROOT/"out"/"flu_v5"; OUT.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(DC/"training_set_features.csv").merge(pd.read_csv(DC/"training_set_labels.csv"), on="respondent_id")
te = pd.read_csv(DC/"test_set_features.csv")
T = ["h1n1_vaccine", "seasonal_vaccine"]
X = tr.drop(columns=["respondent_id"]+T); Xt = te.drop(columns=["respondent_id"])[X.columns]
for c in X.columns:
    if not is_numeric_dtype(X[c]):
        X[c] = X[c].astype("category")
        Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
num = [c for c in X.columns if is_numeric_dtype(X[c])]
med = X[num].median(); X[num] = X[num].fillna(med); Xt[num] = Xt[num].fillna(med)
Xd = pd.get_dummies(X, columns=[c for c in X.columns if not is_numeric_dtype(X[c])], dummy_na=True)
Xtd = pd.get_dummies(Xt, columns=[c for c in Xt.columns if not is_numeric_dtype(Xt[c])], dummy_na=True).reindex(columns=Xd.columns, fill_value=0)
print(f"特征 {Xd.shape} → {Xtd.shape}", flush=True)

oof = {t: {} for t in T}; tst = {t: {} for t in T}
for t in T:
    y = tr[t].values
    for n in ("hist", "et", "lr"): oof[t][n] = np.zeros(len(y)); tst[t][n] = np.zeros(len(Xtd))
    for i1, i2 in StratifiedKFold(5, shuffle=True, random_state=42).split(Xd, y):
        h = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_leaf_nodes=31, random_state=0).fit(Xd.iloc[i1], y[i1])
        oof[t]["hist"][i2] = h.predict_proba(Xd.iloc[i2])[:,1]; tst[t]["hist"] += h.predict_proba(Xtd)[:,1]/5
        e = ExtraTreesClassifier(n_estimators=600, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(Xd.iloc[i1], y[i1])
        oof[t]["et"][i2] = e.predict_proba(Xd.iloc[i2])[:,1]; tst[t]["et"] += e.predict_proba(Xtd)[:,1]/5
        sc = StandardScaler().fit(Xd.iloc[i1][num])
        l = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(Xd.iloc[i1][num]), y[i1])
        oof[t]["lr"][i2] = l.predict_proba(sc.transform(Xd.iloc[i2][num]))[:,1]; tst[t]["lr"] += l.predict_proba(sc.transform(Xtd[num]))[:,1]/5
    print(f"  {t}: " + ", ".join(f"{n}={roc_auc_score(y, oof[t][n]):.5f}" for n in ("hist","et","lr")), flush=True)

# 在 OOF 上搜权重：w·hist + (1-w)·et  （lr 单独弱，先不掺）
best_w, rows = {}, {}
for t in T:
    y = tr[t].values; curve = []
    for w in np.arange(0, 1.01, 0.05):
        a = roc_auc_score(y, w*oof[t]["hist"] + (1-w)*oof[t]["et"])
        curve.append((a, round(float(w),2)))
    curve.sort(reverse=True); best_w[t] = curve[0][1]; rows[t] = curve[:3]
    print(f"  {t} 最优权重 w(hist)={curve[0][1]} → OOF AUC {curve[0][0]:.5f}｜前三 {curve[:3]}", flush=True)
mean_oof = float(np.mean([max(r[0] for r in [rows[t][0]]) for t in T]))
sub = pd.DataFrame({"respondent_id": te["respondent_id"]})
for t in T:
    w = best_w[t]; sub[t] = w*tst[t]["hist"] + (1-w)*tst[t]["et"]
sub.to_csv(OUT/"submission.csv", index=False)
(OUT/"cv.json").write_text(json.dumps({"best_w": best_w, "top3": {t: rows[t] for t in T},
    "v3_cv": 0.86466, "v4_cv": 0.85040, "v3_lb": 0.8621}, ensure_ascii=False, indent=2, default=str))
print(f"★ OOF 融合均值 AUC = {mean_oof:.5f}（v3 CV 0.86466 / v4 CV 0.85040）｜权重 {best_w}", flush=True)
print("→", OUT/"submission.csv", flush=True)
