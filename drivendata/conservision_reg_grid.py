#!/usr/bin/env python3
"""Conser-vision：**正则强度扫描**（ViT-B 特征，含/不含 TTA）—— 拾海 2026-10-07
证据链：该赛榜分与本地留出**负相关**（SVM 0.4428→2.18、MLP 0.6143→3.05），
        而榜上最好的是最简单的 ViT-B + logreg(C=0.5)=1.5268 ⇒ 押"更稳"而不是"更强"。
产出两份候选：C=0.05（无 TTA）与 C=0.05（TTA），留给明日第 2/3 次额度。
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[1]
C = ROOT/"emb_cache"; OUT = ROOT/"out"/"conservision"; OUT.mkdir(parents=True, exist_ok=True)
Xtr = np.load(C/"conservision_train.npy"); Xte = np.load(C/"conservision_test.npy")
Xtrf = np.load(C/"conservision_train_flip.npy"); Xtef = np.load(C/"conservision_test_flip.npy")
lab = pd.read_csv(ROOT/"data"/"conservision"/"train_labels.csv")
lab = lab.columns[1]; y = pd.read_csv(ROOT/"data"/"conservision"/"train_labels.csv")[lab].values
fmt = pd.read_csv(ROOT/"data"/"conservision"/"submission_format.csv")
rng = np.random.default_rng(0); idx = rng.permutation(len(Xtr)); cut = int(len(Xtr)*0.8)
itr, iva = idx[:cut], idx[cut:]
out = {}
for tag, A, B in (("notta", Xtr, Xte), ("tta", (Xtr+Xtrf)/2, (Xte+Xtef)/2)):
    sc = StandardScaler().fit(A[itr])
    for Cv in (0.01, 0.05, 0.2, 0.5):
        m = LogisticRegression(C=Cv, max_iter=2000).fit(sc.transform(A[itr]), y[itr])
        ll = log_loss(y[iva], m.predict_proba(sc.transform(A[iva]))[:, 1], labels=[0, 1])
        out[f"{tag}_C{Cv}"] = round(float(ll), 5)
        print(f"  {tag} C={Cv}: 留出 {ll:.5f}", flush=True)
        if Cv == 0.05:
            p = m.predict_proba(sc.transform(B))[:, 1]
            pd.DataFrame({"id": fmt["id"], lab: p}).to_csv(OUT/f"submission_reg_{tag}_C005.csv", index=False)
json.dump(out, open(OUT/"reg_grid_meta.json","w"), indent=1)
print("  ✅ 出两份候选（reg_notta_C005 / reg_tta_C005）", flush=True)
