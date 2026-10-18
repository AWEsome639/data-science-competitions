#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle name-that-llm：**判断一段文字是哪个大模型写的**（18 分类 ✓ 拾海 2026-10-16 夜）
任务：train.csv = id, prompt_id, text, model（150 提示词 × 18 模型 = 2700 ✓ 类别均衡 ✓）
思路：LLM 归属主要看**文风** ⇒ ① TF-IDF（词 1-2 gram ＋ 字符 3-5 gram）② **文体特征**（句长/标点/词汇丰富度/段落 ✓）
     ③ 线性模型集成（LogReg ＋ SGD ＋ ComplementNB 概率平均 ✓）
注意：先读 sample_submission 的真实格式再写提交 ✓（可能是 Code Competition 的概率表 ✓）
"""
import os, glob, time, json
import numpy as np, pandas as pd

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def find_root():
    if os.environ.get("NTLLM_ROOT"):                     # ★ 本地干跑用 ✓
        return os.environ["NTLLM_ROOT"]
    tree = sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))
    for t in tree[:40]: print("  ", t, flush=True)
    for pat in ("/kaggle/input/*/train.csv", "/kaggle/input/**/train.csv", os.environ.get("NTLLM_ROOT","") + "/train.csv"):
        h = sorted(glob.glob(pat, recursive=True))
        if h: log("train.csv =", h[0]); return os.path.dirname(h[0])
    raise SystemExit("找不到数据 ✗")

def style_feats(texts):
    """★ 文体特征：LLM 归属的关键（模型各有标点/句长/用词习惯 ✓）"""
    import re
    rows = []
    for t in texts:
        t = str(t)
        sents = [s for s in re.split(r"[.!?。！？]+", t) if s.strip()]
        words = re.findall(r"[A-Za-z']+", t)
        uniq = len(set(w.lower() for w in words)) / (len(words) + 1)
        rows.append({
            "n_char": len(t), "n_word": len(words), "n_sent": len(sents),
            "avg_sent_len": np.mean([len(s) for s in sents]) if sents else 0,
            "std_sent_len": np.std([len(s) for s in sents]) if sents else 0,
            "avg_word_len": np.mean([len(w) for w in words]) if words else 0,
            "ttr": uniq,
            "n_comma": t.count(","), "n_semicolon": t.count(";"), "n_colon": t.count(":"),
            "n_dash": t.count("—") + t.count(" - "), "n_quote": t.count('"') + t.count("“"),
            "n_paren": t.count("("), "n_newline": t.count("\n"),
            "cap_ratio": sum(c.isupper() for c in t) / (len(t) + 1),
            "digit_ratio": sum(c.isdigit() for c in t) / (len(t) + 1),
            "punct_ratio": sum(not c.isalnum() and not c.isspace() for c in t) / (len(t) + 1),
            "long_word_ratio": sum(len(w) >= 8 for w in words) / (len(words) + 1),
            "first_word_cap": int(bool(re.match(r"\s*[A-Z]", t))),
            "has_list": int(bool(re.search(r"(^|\n)\s*([-*•]|\d+[.)])\s", t))),
        })
    return pd.DataFrame(rows)

def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.naive_bayes import ComplementNB
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, balanced_accuracy_score   # ★ 该赛指标 = Balanced Accuracy ✓
    from scipy.sparse import hstack, csr_matrix

    root = find_root()
    tr = pd.read_csv(os.path.join(root, "train.csv"))
    te = pd.read_csv(os.path.join(root, "test.csv"))
    log("train", tr.shape, "| test", te.shape, "| 类别", tr.model.nunique())
    y = tr["model"].values
    classes = np.array(sorted(pd.unique(y)))          # ★ 必须 np 数组：列表不能用数组索引 ✗

    # ---- 特征 ----
    tw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    tc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=80000)
    Xw = tw.fit_transform(tr["text"].astype(str)); Xw_t = tw.transform(te["text"].astype(str))
    Xc = tc.fit_transform(tr["text"].astype(str)); Xc_t = tc.transform(te["text"].astype(str))
    S = style_feats(tr["text"]); S_t = style_feats(te["text"])
    mu, sd = S.mean(), S.std().replace(0, 1)
    Ss = csr_matrix(((S - mu) / sd).values); Ss_t = csr_matrix(((S_t - mu) / sd).values)
    lo, hi = S.min(), (S.max() - S.min()).replace(0, 1)
    Sn = csr_matrix(((S - lo) / hi).values); Sn_t = csr_matrix(((S_t - lo) / hi).values)   # ★ 非负版 ✓ 给 NB
    X = hstack([Xw, Xc, Ss]).tocsr(); X_t = hstack([Xw_t, Xc_t, Ss_t]).tocsr()
    Xnb = hstack([Xw, Xc, Sn]).tocsr(); Xnb_t = hstack([Xw_t, Xc_t, Sn_t]).tocsr()        # ★ NB 专用 ✓
    log(f"特征矩阵 {X.shape} ✓（词 {Xw.shape[1]} ＋ 字符 {Xc.shape[1]} ＋ 文体 {Ss.shape[1]}）")

    models = {
        "lr": LogisticRegression(max_iter=2000, C=4.0, n_jobs=4),
        "sgd": SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=3000, random_state=0, n_jobs=4),
        "nb": ComplementNB(alpha=0.3),
    }
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    n, nt = X.shape[0], X_t.shape[0]          # ★ 修：稀疏矩阵不能用 len() ✗
    oof = {k: np.zeros((n, len(classes))) for k in models}
    testp = {k: np.zeros((nt, len(classes))) for k in models}
    for f, (i1, i2) in enumerate(skf.split(X, y), 1):
        for name, m in models.items():
            A, A2, B = (Xnb, Xnb_t, X) if name == "nb" else (X, X_t, X)   # ★ NB 走非负特征 ✓
            m.fit(A[i1], y[i1])
            oof[name][i2] = m.predict_proba(A[i2])
            testp[name] += m.predict_proba(A2) / 5
        acc = {n: balanced_accuracy_score(y[i2], classes[oof[n][i2].argmax(1)]) for n in models}
        log(f"fold {f}: " + " ".join(f"{n}={a:.4f}" for n, a in acc.items()))
    for n in models:
        log(f"★ {n} OOF 平衡准确率 = {balanced_accuracy_score(y, classes[oof[n].argmax(1)]):.5f}")
    # ★ 在 OOF 上搜最优权重（网格步长 0.1 ✓ 不碰测试集 ⇒ 不泄漏 ✓）
    names = list(models)
    best = (None, -1)
    for w1 in np.arange(0, 1.01, 0.1):
        for w2 in np.arange(0, 1.01 - w1 + 1e-9, 0.1):
            w3 = 1 - w1 - w2
            w = dict(zip(names, (w1, w2, w3)))
            acc = balanced_accuracy_score(y, classes[sum(w[n] * oof[n] for n in names).argmax(1)])   # ★ 用真指标搜权重 ✓
            if acc > best[1]: best = (w, acc)
    log("★ 权重搜索最优 =", {k: round(v, 2) for k, v in best[0].items()}, f"⇒ OOF = {best[1]:.5f}")
    W = best[0]
    P = sum(W[n] * testp[n] for n in names)
    P_oof = sum(W[n] * oof[n] for n in names)
    eq = balanced_accuracy_score(y, classes[sum(oof[n] for n in names).argmax(1)])
    log(f"★★ 加权融合 OOF 平衡准确率 = {balanced_accuracy_score(y, classes[P_oof.argmax(1)]):.5f}（等权 {eq:.5f} ✓ 随机 {1/len(classes):.4f} ✓）")

    # ---- 提交格式：先读 sample_submission 真实列 ✓ ----
    sub_path = None
    for pat in ("/kaggle/input/**/sample_submission*", os.environ.get("NTLLM_ROOT","") + "/sample_submission*"):
        h = sorted(glob.glob(pat, recursive=True))
        if h: sub_path = h[0]; break
    cols = None
    if sub_path:
        log("sample_submission =", sub_path)
        sample = pd.read_parquet(sub_path) if sub_path.endswith(".parquet") else pd.read_csv(sub_path)
        cols = list(sample.columns)
        log("其列 =", cols[:22], "…" if len(cols) > 22 else "")
    if cols and len(cols) >= 2 and set(cols[1:]) == set(classes):
        sub = pd.DataFrame(P, columns=classes); sub.insert(0, cols[0], te[cols[0]].values)
    elif cols and len(cols) == 2:
        sub = pd.DataFrame({cols[0]: te[cols[0]].values, cols[1]: [classes[i] for i in P.argmax(1)]})
    else:
        sub = pd.DataFrame({"id": te["id"].values, "model": [classes[i] for i in P.argmax(1)]})
    sub.to_csv("submission.csv", index=False)                     # 备用 ✓
    try:
        sub.to_parquet("submission.parquet", index=False)         # ★ 该赛要求 parquet ✓
        log("★ 已写 submission.parquet（该赛要求的格式 ✓）")
    except Exception as e:
        log("⚠️ parquet 写失败 ⇒", type(e).__name__, str(e)[:80], "（需 pyarrow ✓ Kaggle 自带 ✓）")
    json.dump({
        "weights": {k: float(v) for k, v in W.items()},
        "oof_balanced_acc": float(balanced_accuracy_score(y, classes[P_oof.argmax(1)])),
        "classes": [str(c) for c in classes],
        "n_features": int(X.shape[1]),
        "sub_cols": [str(c) for c in sub.columns],
    }, open("cv_result.json", "w"), indent=2)
    log("★ 已写 submission.csv", sub.shape, "| 列 =", list(sub.columns)[:6])

main()
