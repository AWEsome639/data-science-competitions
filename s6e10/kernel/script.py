#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Playground S6E10：**二分类（AUC）** —— v3（拾海 2026-10-15 夜跑）
★ 关键更正：目标 `satisfaction` 是**布尔**（False 389,296 / True 310,339 ✓）⇒ 指标 **AUC** ✗ 不是回归 ✗
   对照线：我们历史最好 **0.95792**（10-05）｜OOF 0.95876（10-07, LGBM/HistGB 秩融合 ✓）⇒ 目标：超过它 ✓
做法：13 个特征 ＋ **三模型 × 5 折**（LightGBM ✓ HistGB ✓ XGBoost ✓）⇒ **逐模型 OOF 报 AUC** ⇒
      按 OOF AUC 加权的**秩平均** ⇒ 概率提交 ✓（AUC 只看排序 ✓ 秩融合最稳 ✓）
"""
import os, glob, time, json
import numpy as np, pandas as pd

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
SEED = 42
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]

def find_root():
    tree = sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))
    for t in tree[:40]: print("  ", t, flush=True)
    for pat in ("/kaggle/input/*/train.csv", "/kaggle/input/**/train.csv"):
        h = sorted(glob.glob(pat, recursive=True))
        if h: print("  train.csv =", h[0], flush=True); return os.path.dirname(h[0])
    raise SystemExit("找不到数据 ✗")

def fe(df):
    skip = ("id", "satisfaction", "Age", "Flight Distance", "Departure Delay in Minutes",
            "Arrival Delay in Minutes", "Gender", "Customer Type", "Type of Travel", "Class")
    svc = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    svc = [c for c in svc if df[c].nunique() <= 6]
    df = df.copy()
    df["delay_total"] = df["Departure Delay in Minutes"].fillna(0) + df["Arrival Delay in Minutes"].fillna(0)
    df["delay_diff"] = df["Arrival Delay in Minutes"].fillna(0) - df["Departure Delay in Minutes"].fillna(0)
    df["has_delay"] = (df["delay_total"] > 0).astype(np.int8)
    if svc:
        df["svc_mean"] = df[svc].mean(axis=1); df["svc_std"] = df[svc].std(axis=1)
        df["svc_min"] = df[svc].min(axis=1);  df["svc_max"] = df[svc].max(axis=1)
        df["svc_low"] = (df[svc] <= 2).sum(axis=1); df["svc_high"] = (df[svc] >= 4).sum(axis=1)
        df["svc_range"] = df["svc_max"] - df["svc_min"]
        df["svc_wifi_online"] = df.get("Inflight wifi service", 0) + df.get("Ease of Online booking", 0)
    df["dist_per_age"] = df["Flight Distance"] / df["Age"].clip(lower=1)
    df["age_bin"] = pd.cut(df["Age"], bins=[0, 20, 30, 40, 50, 60, 100], labels=False).astype(np.int8)
    return df

def main():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    import lightgbm as lgb
    try:
        import xgboost as xgb; HAS_XGB = True
    except Exception: HAS_XGB = False
    log("xgboost 可用:", HAS_XGB)

    root = find_root(); log("root =", root)
    tr = pd.read_csv(os.path.join(root, "train.csv")); te = pd.read_csv(os.path.join(root, "test.csv"))
    y = (tr.pop("satisfaction").astype(str).str.lower() == "true").astype(int).values
    te_id = te["id"].values
    log(f"train {tr.shape} ✓ test {te.shape} ✓ 正例率 {y.mean():.4f}")
    full = fe(pd.concat([tr, te], ignore_index=True))
    X = full.iloc[:len(tr)].reset_index(drop=True); Xt = full.iloc[len(tr):].reset_index(drop=True)
    for c in CATS:
        X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    log("特征数", X.shape[1])

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = list(skf.split(X, y))
    oofs, preds, names = {}, {}, []

    # ---- LightGBM ----
    p_lgb = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=96, min_data_in_leaf=60,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
                 verbosity=-1, num_threads=4, seed=SEED)
    o = np.zeros(len(X)); pt = np.zeros(len(Xt)); iters = []
    for k, (i1, i2) in enumerate(folds, 1):
        t0 = time.time()
        m = lgb.train(p_lgb, lgb.Dataset(X.iloc[i1], y[i1], categorical_feature=CATS), num_boost_round=4000,
                      valid_sets=[lgb.Dataset(X.iloc[i2], y[i2], categorical_feature=CATS)],
                      callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(0)])
        o[i2] = m.predict(X.iloc[i2], num_iteration=m.best_iteration); pt += m.predict(Xt, num_iteration=m.best_iteration)/5
        iters.append(m.best_iteration); log(f"lgb fold {k} iter={m.best_iteration} auc={roc_auc_score(y[i2], o[i2]):.5f} ({time.time()-t0:.0f}s)")
    oofs["lgb"] = o; preds["lgb"] = pt; log(f"★ lgb OOF AUC = {roc_auc_score(y, o):.5f}｜iters={iters}")

    # ---- HistGB（类别列转 codes ✓）----
    Xh = X.copy(); Xth = Xt.copy()
    for c in CATS:
        Xh[c] = Xh[c].cat.codes.astype(np.int16); Xth[c] = Xth[c].cat.codes.astype(np.int16)
    o = np.zeros(len(X)); pt = np.zeros(len(Xt))
    for k, (i1, i2) in enumerate(folds, 1):
        m = HistGradientBoostingClassifier(max_iter=1200, learning_rate=0.05, max_leaf_nodes=64,
                                           early_stopping=True, validation_fraction=0.1, random_state=SEED)
        m.fit(Xh.iloc[i1], y[i1])
        o[i2] = m.predict_proba(Xh.iloc[i2])[:, 1]; pt += m.predict_proba(Xth)[:, 1]/5
    oofs["hgb"] = o; preds["hgb"] = pt; log(f"★ hgb OOF AUC = {roc_auc_score(y, o):.5f}")

    # ---- XGBoost ----
    if HAS_XGB:
        o = np.zeros(len(X)); pt = np.zeros(len(Xt))
        for k, (i1, i2) in enumerate(folds, 1):
            m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=8, subsample=0.8,
                                  colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
                                  enable_categorical=True, eval_metric="auc", early_stopping_rounds=120,
                                  random_state=SEED, n_jobs=4, verbosity=0)
            m.fit(X.iloc[i1], y[i1], eval_set=[(X.iloc[i2], y[i2])], verbose=False)
            o[i2] = m.predict_proba(X.iloc[i2])[:, 1]; pt += m.predict_proba(Xt)[:, 1]/5
        oofs["xgb"] = o; preds["xgb"] = pt; log(f"★ xgb OOF AUC = {roc_auc_score(y, o):.5f}")

    # ---- 秩融合（按 OOF AUC 加权 ✓ AUC 只看排序 ✓）----
    from scipy.stats import rankdata
    aucs = {k: roc_auc_score(y, v) for k, v in oofs.items()}
    w = {k: max(0.0, a - 0.94) for k, a in aucs.items()}          # 0.94 为基线 ⇒ 只有明显好的才加权 ✓
    tot = sum(w.values()) or 1.0
    blend_oof = sum(w[k]/tot * rankdata(oofs[k]) for k in oofs)
    blend_pred = sum(w[k]/tot * rankdata(preds[k]) for k in preds)
    log(f"各模型 AUC {({k: round(v,5) for k,v in aucs.items()})}｜权重 {({k: round(v/tot,3) for k,v in w.items()})}")
    log(f"★★ 融合 OOF AUC = {roc_auc_score(y, blend_oof):.5f}（对照历史最好 OOF 0.95876 ✓ 线上 0.95792 ✓）")
    sub = pd.DataFrame({"id": te_id, "satisfaction": blend_pred / len(blend_pred)})   # 归一到 0–1 ✓
    sub.to_csv("submission.csv", index=False)
    json.dump({"aucs": aucs, "blend_oof_auc": float(roc_auc_score(y, blend_oof)),
               "n_feat": int(X.shape[1]), "iters_lgb": iters}, open("cv_result.json", "w"), indent=2)
    log("★ 已写 submission.csv", sub.shape)

main()
