#!/usr/bin/env python3
"""Conser-vision：CLIP 特征上做 5 折 CV 选头 + 调参（比单次 15% 留出可靠），再全量重训出提交。"""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
D, C = ROOT/"data"/"conservision", ROOT/"emb_cache"
X = np.load(C/"conservision_train.npy"); Xte = np.load(C/"conservision_test.npy")
tr = pd.read_csv(D/"train_features.csv"); lab = pd.read_csv(D/"train_labels.csv")
te = pd.read_csv(D/"test_features.csv"); fmt = pd.read_csv(D/"submission_format.csv")
CLS = [c for c in fmt.columns if c != "id"]
m = tr.merge(lab, on="id"); y = m[CLS].values.argmax(1)
print(f"特征 {X.shape} 测试 {Xte.shape}", flush=True)

skf = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}
for Cv in (1, 2, 4, 8, 16):
    lls, accs = [], []
    for i1, i2 in skf.split(X, y):
        sc = StandardScaler().fit(X[i1])
        clf = LogisticRegression(C=Cv, max_iter=3000, n_jobs=-1).fit(sc.transform(X[i1]), y[i1])
        p = clf.predict_proba(sc.transform(X[i2]))
        lls.append(log_loss(y[i2], p, labels=list(range(len(CLS)))))
        accs.append((p.argmax(1) == y[i2]).mean())
    res[Cv] = (float(np.mean(lls)), float(np.mean(accs)))
    print(f"  C={Cv:<3} 5折 logloss {res[Cv][0]:.4f}  acc {res[Cv][1]:.4f}", flush=True)
bestC = min(res, key=lambda k: res[k][0])
print(f"★ 最优 C={bestC}（CV logloss {res[bestC][0]:.4f}）｜ 单次留出曾给 1.0469、线上 1.5268", flush=True)

sc = StandardScaler().fit(X)
clf = LogisticRegression(C=bestC, max_iter=4000, n_jobs=-1).fit(sc.transform(X), y)
P = clf.predict_proba(sc.transform(Xte)); P = np.clip(P, 1e-9, 1); P = P / P.sum(1, keepdims=True)
sub = pd.DataFrame({"id": te["id"]})
for i, c in enumerate(CLS): sub[c] = P[:, i]
out = ROOT/"out"/"conservision"/"submission_head_cv.csv"; sub.to_csv(out, index=False)
(ROOT/"out"/"conservision"/"head_cv_meta.json").write_text(json.dumps(
    {"best_C": bestC, "cv": res, "checks": {"rows": int(len(sub))}}, ensure_ascii=False, indent=2))
print("自查:", {"行数=4464": len(sub) == 4464, "列名一致": list(sub.columns) == list(fmt.columns),
                "每行和为1": bool(np.allclose(sub[CLS].sum(1), 1, atol=1e-6))}, flush=True)
print("→", out, flush=True)
