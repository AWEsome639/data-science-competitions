#!/usr/bin/env python3
"""Conser-vision：**ViT-B 与 ViT-L 概率融合**（拾海 2026-10-08 夜，纯后台）
依据：线上最好 1.5268 = ViT-B + logreg；ViT-L / MLP / 强正则版都更差。
      ⇒ 两个**不同骨干**的错误往往不相关 ⇒ 概率平均有机会比单骨干更稳。
产出：out/conservision/submission_blendBL.csv（9 列，平台要求的表头）
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT = Path('.').resolve(); C = ROOT/'emb_cache'; D = ROOT/'data'/'conservision'
lab = pd.read_csv(D/'train_labels.csv')
y = lab.iloc[:, 1:].values.argmax(axis=1)   # ★ 8 列 one-hot ⇒ argmax 取类别
fmt = pd.read_csv(D/'submission_format.csv')
def norm(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
def load(tag, f):
    a = np.load(C/f'conservision{f}_{tag}.npy')
    b = np.load(C/f'conservision{f}_{tag}_flip.npy') if (C/f'conservision{f}_{tag}_flip.npy').exists() else None
    return norm(a + b) if b is not None else norm(a)
# TTA = 原图与翻转平均（与今天已提交的两笔同源）
XB = load('train', '');  XBt = load('test', '')
XL = load('train', '_l'); XLt = load('test', '_l')
print(f"  ViT-B {XB.shape}｜ViT-L {XL.shape}", flush=True)
PB, PL = [], []
for X, Xt, name in ((XB, XBt, 'B'), (XL, XLt, 'L')):
    m = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1).fit(X, y)
    PB.append(m.predict_proba(Xt)); print(f"  {name} 训练完成（训练准确率 {m.score(X, y):.4f}）", flush=True)
blend = 0.5 * PB[0] + 0.5 * PB[1]
sub = pd.DataFrame(blend, columns=list(fmt.columns[1:]))
sub.insert(0, 'id', fmt['id'])
out = ROOT/'out'/'conservision'/'submission_blendBL.csv'
sub.to_csv(out, index=False)
print(f"  → {out}（{len(sub)} 行｜中位最大概率 {np.median(blend.max(axis=1)):.3f}）", flush=True)
