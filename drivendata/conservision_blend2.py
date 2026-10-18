#!/usr/bin/env python3
"""Conser-vision：**融合权重扫描**（拾海 2026-10-09 08:3x）
榜上证据：0.5·ViT-B ＋ 0.5·ViT-L = **1.3518**（新最好，旧最好 1.5268）⇒ 融合有效。
三笔：w73（B 0.7／L 0.3）｜w37（B 0.3／L 0.7）｜geo（**几何平均**，概率分布常用且更稳）
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT = Path('.').resolve(); C = ROOT/'emb_cache'; D = ROOT/'data'/'conservision'
lab = pd.read_csv(D/'train_labels.csv'); y = lab.iloc[:, 1:].values.argmax(axis=1)
fmt = pd.read_csv(D/'submission_format.csv')
nz = lambda a: a/(np.linalg.norm(a, axis=1, keepdims=True)+1e-9)
def load(tag, f):
    a = np.load(C/f'conservision{f}_{tag}.npy'); b = np.load(C/f'conservision{f}_{tag}_flip.npy')
    return nz(a + b)
PB = LogisticRegression(max_iter=2000, C=1.0).fit(load('train',''), y).predict_proba(load('test',''))
PL = LogisticRegression(max_iter=2000, C=1.0).fit(load('train','_l'), y).predict_proba(load('test','_l'))
outs = {"w73": 0.7*PB + 0.3*PL, "w37": 0.3*PB + 0.7*PL, "geo": np.sqrt(np.clip(PB,1e-9,None)*np.clip(PL,1e-9,None))}
for tag, M in outs.items():
    M = M / M.sum(axis=1, keepdims=True)
    sub = pd.DataFrame(M, columns=list(fmt.columns[1:])); sub.insert(0, 'id', fmt['id'])
    p = ROOT/'out'/'conservision'/f'submission_blend_{tag}.csv'; sub.to_csv(p, index=False)
    print(f"  {tag}: → {p.name}", flush=True)
