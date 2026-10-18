#!/usr/bin/env python3
"""Conser-vision：**排名融合**（拾海 2026-10-09）
概率平均已破纪录（1.3518）。排名融合（RRF 思路）对置信度尺度不敏感，常与概率平均互补。
做法：对每个样本，取两个骨干各自 8 类的排名，按 1/(k+rank) 相加（k=60）⇒ 归一化当概率
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT = Path('.').resolve(); C = ROOT/'emb_cache'; D = ROOT/'data'/'conservision'
lab = pd.read_csv(D/'train_labels.csv'); y = lab.iloc[:, 1:].values.argmax(axis=1)
fmt = pd.read_csv(D/'submission_format.csv')
nz = lambda a: a/(np.linalg.norm(a, axis=1, keepdims=True)+1e-9)
def load(tag, f):
    return nz(np.load(C/f'conservision{f}_{tag}.npy') + np.load(C/f'conservision{f}_{tag}_flip.npy'))
PB = LogisticRegression(max_iter=2000, C=1.0).fit(load('train',''), y).predict_proba(load('test',''))
PL = LogisticRegression(max_iter=2000, C=1.0).fit(load('train','_l'), y).predict_proba(load('test','_l'))
def rrf(P, k=60):
    order = np.argsort(-P, axis=1); R = np.zeros_like(P)
    for i in range(P.shape[0]): R[i, order[i]] = 1.0/(k + np.arange(P.shape[1]))
    return R
M = rrf(PB) + rrf(PL); M = M/M.sum(axis=1, keepdims=True)
sub = pd.DataFrame(M, columns=list(fmt.columns[1:])); sub.insert(0, 'id', fmt['id'])
p = ROOT/'out'/'conservision'/'submission_blend_rank.csv'; sub.to_csv(p, index=False)
print(f"  → {p.name}", flush=True)
