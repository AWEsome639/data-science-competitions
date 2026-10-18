#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""name-that-llm · **禁网推理内核**（该赛硬要求：提交内核必须禁网 ✗ ✓）
输入：`kernel_sources` 挂载的微调权重（来自 andrewoscar/name-that-llm-finetune ✓）
      —— 找不到权重 ⇒ **自动回退 TF-IDF ＋ 文体特征** ✓（任何情况都交得出东西 ✓）
输出：**submission.parquet**（列 `id,model` ✓ 该赛硬要求 ✗）
"""
import os, glob, time, json
import numpy as np, pandas as pd

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def find_root():
    for pat in ("/kaggle/input/competitions/*/train.csv", "/kaggle/input/*/train.csv", "/kaggle/input/**/train.csv"):
        h = sorted(glob.glob(pat, recursive=True))
        if h: log("train.csv =", h[0]); return os.path.dirname(h[0])
    raise SystemExit("找不到数据 ✗")

def find_model_dir():
    """找挂载进来的权重目录（含 config.json ＋ labels.json ✓）"""
    for pat in ("/kaggle/input/**/labels.json", "/kaggle/input/**/config.json"):
        for h in sorted(glob.glob(pat, recursive=True)):
            d = os.path.dirname(h)
            if os.path.exists(os.path.join(d, "labels.json")) and os.path.exists(os.path.join(d, "config.json")):
                log("发现权重目录 =", d); return d
    return None

def style_feats(texts):
    import re
    rows = []
    for t in texts:
        t = str(t); sents = [s for s in re.split(r"[.!?。！？]+", t) if s.strip()]
        words = re.findall(r"[A-Za-z']+", t)
        rows.append({"n_char": len(t), "n_word": len(words), "n_sent": len(sents),
            "avg_sent_len": np.mean([len(s) for s in sents]) if sents else 0,
            "std_sent_len": np.std([len(s) for s in sents]) if sents else 0,
            "avg_word_len": np.mean([len(w) for w in words]) if words else 0,
            "ttr": len(set(w.lower() for w in words)) / (len(words) + 1),
            "n_comma": t.count(","), "n_semicolon": t.count(";"), "n_colon": t.count(":"),
            "n_dash": t.count("—") + t.count(" - "), "n_quote": t.count('"') + t.count("“"),
            "n_paren": t.count("("), "n_newline": t.count("\n"),
            "cap_ratio": sum(c.isupper() for c in t) / (len(t) + 1),
            "digit_ratio": sum(c.isdigit() for c in t) / (len(t) + 1),
            "punct_ratio": sum(not c.isalnum() and not c.isspace() for c in t) / (len(t) + 1),
            "long_word_ratio": sum(len(w) >= 8 for w in words) / (len(words) + 1),
            "first_word_cap": int(bool(re.match(r"\s*[A-Z]", t))),
            "has_list": int(bool(re.search(r"(^|\n)\s*([-*•]|\d+[.)])\s", t)))})
    return pd.DataFrame(rows)

def tfidf_path(tr, te, classes):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    from scipy.sparse import hstack, csr_matrix
    y = tr["model"].values                                  # ★ 字符串标签 ✓ 与 classes 同型 ✗
    tw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    tc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=80000)
    Xw = tw.fit_transform(tr["text"].astype(str)); Xw_t = tw.transform(te["text"].astype(str))
    Xc = tc.fit_transform(tr["text"].astype(str)); Xc_t = tc.transform(te["text"].astype(str))
    S, S_t = style_feats(tr["text"]), style_feats(te["text"])
    mu, sd = S.mean(), S.std().replace(0, 1)
    Ss = csr_matrix(((S - mu) / sd).values); Ss_t = csr_matrix(((S_t - mu) / sd).values)
    X = hstack([Xw, Xc, Ss]).tocsr(); X_t = hstack([Xw_t, Xc_t, Ss_t]).tocsr()
    oof = np.zeros((X.shape[0], len(classes))); tp = np.zeros((X_t.shape[0], len(classes)))
    for i1, i2 in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = LogisticRegression(max_iter=2000, C=4.0); m.fit(X[i1], y[i1])
        oof[i2] = m.predict_proba(X[i2]); tp += m.predict_proba(X_t) / 5
    ba = float(balanced_accuracy_score(y, classes[oof.argmax(1)]))
    log(f"★ TF-IDF 回退 OOF 平衡准确率 = {ba:.5f}")
    return tp, ba

def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    root = find_root()
    tr = pd.read_csv(os.path.join(root, "train.csv")); te = pd.read_csv(os.path.join(root, "test.csv"))
    classes = np.array(sorted(pd.unique(tr["model"])))
    log("train", tr.shape, "| test", te.shape, "| 类别", len(classes), "| CUDA =", torch.cuda.is_available())
    mdir = find_model_dir()
    if mdir:
        meta = json.load(open(os.path.join(mdir, "labels.json")))
        classes = np.array(meta.get("classes", list(classes))); MAXLEN = int(meta.get("maxlen", 256))
        tok = AutoTokenizer.from_pretrained(mdir)
        model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
        if torch.cuda.is_available(): model = model.cuda()
        preds = []
        with torch.no_grad():
            for i in range(0, len(te), 64):
                enc = tok(list(te["text"].astype(str)[i:i + 64]), truncation=True, max_length=MAXLEN,
                          padding=True, return_tensors="pt")
                if torch.cuda.is_available(): enc = {k: v.cuda() for k, v in enc.items()}
                preds.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
        P = np.vstack(preds); oof_bal = -1.0; path = "finetune"
        log("★ 用微调权重推理 ✓", P.shape)
    else:
        log("⚠️ 未找到微调权重 ⇒ 回退 TF-IDF ✓（这是允许的兜底 ✓）")
        P, oof_bal = tfidf_path(tr, te, classes); path = "tfidf-fallback"
    sub = pd.DataFrame({"id": te["id"].values, "model": [classes[i] for i in P.argmax(1)]})
    sub.to_csv("submission.csv", index=False); sub.to_parquet("submission.parquet", index=False)
    json.dump({"path": path, "oof_balanced_acc": oof_bal, "n_test": int(len(sub)),
               "classes": [str(c) for c in classes]}, open("cv_result.json", "w"), indent=2)
    log("★ 已写 submission.parquet", sub.shape, "| 路径 =", path)

main()
