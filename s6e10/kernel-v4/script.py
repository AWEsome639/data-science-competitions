#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Playground S6E10 v4：**伪标签 ＋ 目标编码 ＋ CatBoost ＋ 爬山法加权**（拾海 2026-10-15 夜跑）
对照（换算尺 ✓）：线上 > 0.95792 ⇒ OOF 需 ≳ 0.9588 ✓
v3 的错（已改 ✓）：① 融合权重拍脑袋 ✗ ⇒ 本版用**爬山法在 OOF 上选权重** ✓
                    ② 特征只有 13 个 ✗ ⇒ 本版加**目标编码 ＋ 交互** ✓
                    ③ 无伪标签 ✗ ⇒ 本版把测试集**高置信预测并入训练**再训一轮 ✓
"""
import os, glob, time, json
import numpy as np, pandas as pd

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
SEED = 42
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]

def find_root():
    for pat in ("/kaggle/input/*/train.csv", "/kaggle/input/**/train.csv"):
        h = sorted(glob.glob(pat, recursive=True))
        if h: log("train.csv =", h[0]); return os.path.dirname(h[0])
    raise SystemExit("找不到数据 ✗")

def base_fe(df):
    skip = ("id", "satisfaction", "Age", "Flight Distance", "Departure Delay in Minutes",
            "Arrival Delay in Minutes", "Gender", "Customer Type", "Type of Travel", "Class")
    svc = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    svc = [c for c in svc if df[c].nunique() <= 6]
    d = df.copy()
    d["delay_total"] = d["Departure Delay in Minutes"].fillna(0) + d["Arrival Delay in Minutes"].fillna(0)
    d["delay_diff"] = d["Arrival Delay in Minutes"].fillna(0) - d["Departure Delay in Minutes"].fillna(0)
    d["has_delay"] = (d["delay_total"] > 0).astype(np.int8)
    d["svc_mean"] = d[svc].mean(axis=1); d["svc_std"] = d[svc].std(axis=1)
    d["svc_min"] = d[svc].min(axis=1);  d["svc_max"] = d[svc].max(axis=1)
    d["svc_low"] = (d[svc] <= 2).sum(axis=1); d["svc_high"] = (d[svc] >= 4).sum(axis=1)
    d["svc_range"] = d["svc_max"] - d["svc_min"]
    d["age_bin"] = pd.cut(d["Age"], bins=[0, 20, 30, 40, 50, 60, 100], labels=False).astype(np.int8)
    d["dist_per_age"] = d["Flight Distance"] / d["Age"].clip(lower=1)
    # ★ v4 新增：交互（字符串拼接 ＋ 数值交互 ✓）
    d["cls_cust_trav"] = d["Class"].astype(str) + "_" + d["Customer Type"].astype(str) + "_" + d["Type of Travel"].astype(str)
    d["age_x_class"] = d["age_bin"] * 10 + d["Class"].astype("category").cat.codes
    d["delay_x_class"] = d["delay_total"].clip(0, 300) * d["Class"].astype("category").cat.codes
    d["svcmean_x_trav"] = d["svc_mean"] * d["Type of Travel"].astype("category").cat.codes
    d["svc_low_x_cust"] = d["svc_low"] * d["Customer Type"].astype("category").cat.codes
    return d, svc

def add_te(tr_df, te_df, cols, y):
    """★ 目标编码（**无泄漏** ✓）：训练行用**折外**均值 ✓ 测试行用**全训练集**均值 ✓
    ⚠️ 踩过的坑：直接用 groupby.transform('mean') 会把自身标签算进去 ✗ ⇒ CV 虚高 ✗"""
    from sklearn.model_selection import StratifiedKFold
    for c in cols:
        te_tr = np.full(len(tr_df), np.nan)
        for i1, i2 in StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr_df, y):
            m = pd.Series(y[i1]).groupby(tr_df[c].iloc[i1].values).mean()
            te_tr[i2] = pd.Series(tr_df[c].iloc[i2].values).map(m).values
        te_tr = np.where(np.isnan(te_tr), y.mean(), te_tr)
        m_all = pd.Series(y).groupby(tr_df[c].values).mean()
        te_te = pd.Series(te_df[c].values).map(m_all).fillna(y.mean()).values
        tr_df[c + "_te"] = te_tr
        te_df[c + "_te"] = te_te
    return tr_df, te_df

def main():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from scipy.stats import rankdata
    import lightgbm as lgb, xgboost as xgb
    try:
        from catboost import CatBoostClassifier; HAS_CAT = True
    except Exception:
        HAS_CAT = False
    log("catboost 可用:", HAS_CAT)

    root = find_root()
    tr = pd.read_csv(os.path.join(root, "train.csv")); te = pd.read_csv(os.path.join(root, "test.csv"))
    y = (tr.pop("satisfaction").astype(str).str.lower() == "true").astype(int).values
    te_id = te["id"].values
    log(f"train {tr.shape} ✓ test {te.shape} ✓ 正例率 {y.mean():.4f}")

    def build(tr_df, te_df, y):
        # 两半各自过 base_fe（分类列的 cat.codes 需一致 ⇒ 先合并算 codes 再拆开 ✓）
        both, svc = base_fe(pd.concat([tr_df, te_df], ignore_index=True))
        n = len(tr_df)
        A = both.iloc[:n].reset_index(drop=True); B = both.iloc[n:].reset_index(drop=True)
        A, B = add_te(A, B, ["cls_cust_trav", "age_x_class"], y)      # ★ 无泄漏 ✓
        return A, B, svc

    def fit_predict(X, Xt, y, label, pseudo=None):
        """LightGBM ＋ XGBoost（＋ CatBoost）各 5 折 ⇒ 返回 {模型: (oof, test_pred)}
        ★ OOF 只在**原始训练行**上计算（伪标签行不参与评分 ✓ 原始行恒在 Xtr 头部 ✓）"""
        Xtr, ytr = X, y
        if pseudo is not None:
            Xtr = pd.concat([X, pseudo[0]], ignore_index=True)
            ytr = np.concatenate([y, pseudo[1]])
            log(f"  {label}: 并入伪标签 {len(pseudo[1])} 条 ⇒ 训练 {Xtr.shape}")
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr))
        n0 = len(X)
        base = {}
        # ---------- LightGBM ----------
        o = np.zeros(n0); pt = np.zeros(len(Xt)); iters = []
        for i1, i2 in folds:
            m = lgb.train(dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=128,
                               min_data_in_leaf=50, feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
                               lambda_l2=2.0, verbosity=-1, num_threads=4, seed=SEED),
                          lgb.Dataset(Xtr.iloc[i1], ytr[i1], categorical_feature=CATS), num_boost_round=4000,
                          valid_sets=[lgb.Dataset(Xtr.iloc[i2], ytr[i2], categorical_feature=CATS)],
                          callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(0)])
            val = i2[i2 < n0]                                   # ★ 只填原始行 ✓
            if len(val): o[val] = m.predict(X.iloc[val], num_iteration=m.best_iteration)
            pt += m.predict(Xt, num_iteration=m.best_iteration) / len(folds)
            iters.append(m.best_iteration)
        base["lgb"] = (o, pt); log(f"  {label} lgb OOF AUC = {roc_auc_score(y, o):.5f}｜iters={iters}")
        # ---------- XGBoost ----------
        o = np.zeros(n0); pt = np.zeros(len(Xt))
        for i1, i2 in folds:
            m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=8, subsample=0.8,
                                  colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
                                  enable_categorical=True, eval_metric="auc", early_stopping_rounds=120,
                                  random_state=SEED, n_jobs=4, verbosity=0)
            m.fit(Xtr.iloc[i1], ytr[i1], eval_set=[(Xtr.iloc[i2], ytr[i2])], verbose=False)
            val = i2[i2 < n0]
            if len(val): o[val] = m.predict_proba(X.iloc[val])[:, 1]
            pt += m.predict_proba(Xt)[:, 1] / len(folds)
        base["xgb"] = (o, pt); log(f"  {label} xgb OOF AUC = {roc_auc_score(y, o):.5f}")
        # ---------- CatBoost（类别特征原生支持 ✓）----------
        if HAS_CAT:
            # ★ 修：CatBoost 要求**所有** category 列都列进 cat_features ✗ ⇒ 全部转 str 并声明 ✓
            Xc = Xtr.copy(); Xtc = Xt.copy(); cat_cols = []
            for c in Xc.columns:
                if not pd.api.types.is_numeric_dtype(Xc[c]):
                    Xc[c] = Xc[c].astype(str); Xtc[c] = Xtc[c].astype(str); cat_cols.append(c)
            for c in CATS:
                if c not in cat_cols: cat_cols.append(c)
            log(f"  {label} CatBoost cat_features = {cat_cols}")
            o = np.zeros(n0); pt = np.zeros(len(Xt))
            for i1, i2 in folds:
                m = CatBoostClassifier(iterations=3000, learning_rate=0.04, depth=8, l2_leaf_reg=3.0,
                                       loss_function="Logloss", eval_metric="AUC", random_seed=SEED,
                                       od_type="Iter", od_wait=150, verbose=False, thread_count=4)
                m.fit(Xc.iloc[i1], ytr[i1], eval_set=(Xc.iloc[i2], ytr[i2]), cat_features=cat_cols)
                val = i2[i2 < n0]
                if len(val): o[val] = m.predict_proba(Xc.iloc[val])[:, 1]
                pt += m.predict_proba(Xtc)[:, 1] / len(folds)
            base["cat"] = (o, pt); log(f"  {label} cat OOF AUC = {roc_auc_score(y, o):.5f}")
        return base

    X, Xt, svc = build(tr, te, y)
    for c in CATS:
        X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    # ★ 修：残留的字符串列（如 cls_cust_trav ✓）LightGBM 不收 ✗ ⇒ 一律转 category ✓
    obj_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and str(X[c].dtype) != "category"]
    for c in obj_cols:
        X[c] = X[c].astype("category"); Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    log("特征数", X.shape[1], "｜转 category 的列:", obj_cols)
    bad = [c for c in X.columns if not (pd.api.types.is_numeric_dtype(X[c]) or str(X[c].dtype) == "category")]
    assert not bad, f"仍有坏 dtype ✗ {bad}"

    # ---- 第 1 轮（无伪标签 ✓）----
    r1 = fit_predict(X, Xt, y, "pass1")
    log("pass1 完成 ✓")

    # ---- 伪标签（用 lgb 的第 1 轮预测 ✓ 高置信 ✓）----
    p_te = rankdata(r1["lgb"][1]) / len(r1["lgb"][1])
    conf = (p_te < 0.02) | (p_te > 0.98)
    Xp = Xt[conf].copy(); yp = (p_te[conf] > 0.5).astype(int)
    log(f"伪标签：{conf.sum()} / {len(conf)} 条高置信（{conf.mean()*100:.1f}%）")

    # ---- 第 2 轮（含伪标签 ✓）----
    r2 = fit_predict(X, Xt, y, "pass2", pseudo=(Xp, yp))
    log("pass2 完成 ✓")

    # ---- 爬山法加权（在 OOF 上 ✓）----
    def hill(keys, rounds=30):
        aucs = {k: roc_auc_score(y, r2[k][0]) for k in keys}
        log("  各模型 OOF AUC " + str({k: round(v, 5) for k, v in aucs.items()}))
        cur = {k: 0.0 for k in keys}; best = 0.0
        for _ in range(rounds):
            cand, cs = None, best
            for k in keys:
                w = dict(cur); w[k] += 1
                s = sum(w[j] * rankdata(r2[j][0]) for j in keys); s /= sum(w.values())
                a = roc_auc_score(y, s)
                if a > cs: cs, cand = a, w
            if cand is None: break
            cur, best = cand, cs
        return cur, best
    w, best_auc = hill(list(r2.keys()))
    log(f"★★ 爬山法融合 OOF AUC = {best_auc:.5f}｜权重 {w}")
    tot = sum(w.values()) or 1
    pred = sum(w[k] / tot * rankdata(r2[k][1]) for k in r2)
    sub = pd.DataFrame({"id": te_id, "satisfaction": pred / len(pred)})
    sub.to_csv("submission.csv", index=False)
    json.dump({"blend_oof": float(best_auc), "weights": w,
               "single": {k: float(roc_auc_score(y, r2[k][0])) for k in r2},
               "n_feat": int(X.shape[1]), "pseudo": int(conf.sum())}, open("cv_result.json", "w"), indent=2)
    log("★ 已写 submission.csv", sub.shape)

main()
