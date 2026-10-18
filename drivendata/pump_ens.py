#!/usr/bin/env python3
"""Pump 第三轮 d —— V0（原生类别 top200+rare）与 V1（one-hot 丢高基数）的**概率集成**。

判据（本轮学到的）：**只在 `GroupKFold(ward)` 上比较**（"没见过的地方"口径，随机折乐观 0.05）。
两把尺子上 V0 与 V1 的差都稳定在 +0.008，说明两者互补；集成通常再涨一点点。
只有集成在 GroupKFold 上**明确超过两者**（≥ +0.002）才写提交。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pump"
OUT = ROOT / "out" / "pump_ens"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from pump_groupkfold import build_v0, build_v1, cat_cols, date_parts, load  # noqa: E402

WS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)   # w = V1 的权重


def m0():
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                          categorical_features="from_dtype", random_state=0)


def m1():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def main() -> int:
    t0 = time.time()
    X, y = load()
    A = date_parts(X)
    groups = A["ward"].astype(str).values
    B0 = build_v0(A)
    C1, dropped = build_v1(A)
    folds = list(GroupKFold(n_splits=5).split(A, y, groups))
    print(f"train={A.shape} V0={B0.shape} V1={C1.shape} 丢 {len(dropped)} 列 | GroupKFold(ward)", flush=True)

    p0 = np.zeros((len(A), 3)); p1 = np.zeros((len(A), 3))
    for k, (ti, vi) in enumerate(folds):
        a = m0(); a.fit(B0.iloc[ti], y[ti]); p0[vi] = a.predict_proba(B0.iloc[vi])
        b = m1(); b.fit(C1.iloc[ti], y[ti]); p1[vi] = b.predict_proba(C1.iloc[vi])
        print(f"  gfold{k} V0={accuracy_score(y[vi], p0[vi].argmax(1)):.5f} "
              f"V1={accuracy_score(y[vi], p1[vi].argmax(1)):.5f} ({time.time()-t0:.0f}s)", flush=True)

    acc = {w: float(accuracy_score(y, ((1 - w) * p0 + w * p1).argmax(1))) for w in WS}
    base0, base1 = acc[0.0], acc[1.0]
    print("GroupKFold(ward) acc: " + " | ".join(f"w={w:.1f}:{acc[w]:.5f}" for w in WS), flush=True)
    bw = max(WS, key=lambda w: acc[w])
    best = acc[bw]
    gain = best - max(base0, base1)
    print(f"== V0={base0:.5f} V1={base1:.5f} 集成(w={bw})={best:.5f} 相对最好单模型 {gain:+.5f}", flush=True)

    if gain >= 0.002 and bw not in (0.0, 1.0):
        a = m0(); a.fit(B0, y)
        b = m1(); b.fit(C1, y)
        te = date_parts(pd.read_csv(DATA / "test_set_values.csv"))
        ids = pd.read_csv(DATA / "test_set_values.csv")["id"].values
        T0, T1, _ = build_v1(te) if False else (None, None, None)
        # 测试集要用与训练一致的列
        tt = pd.read_csv(DATA / "test_set_values.csv")
        teA = date_parts(tt)
        B0t = build_v0(pd.concat([A, teA], ignore_index=True)).iloc[len(A):]
        C1t, _ = build_v1(pd.concat([A, teA], ignore_index=True))
        C1t = C1t.iloc[len(A):]
        pb0 = a.predict_proba(B0t)
        pb1 = b.predict_proba(C1t)
        pred = ((1 - bw) * pb0 + bw * pb1).argmax(1)
        cats = sorted(pd.read_csv(DATA / "training_set_labels.csv")["status_group"].unique())
        sub = pd.DataFrame({"id": ids, "status_group": [cats[i] for i in pred]})
        fmt = pd.read_csv(DATA / "submission_format.csv")
        sub = sub.set_index("id").reindex(fmt["id"].values).reset_index()
        assert sub.shape == fmt.shape and sub.notna().all().all()
        sub.to_csv(OUT / "submission.csv", index=False)
        print(f"wrote {OUT/'submission.csv'} rows={len(sub)}", flush=True)
    else:
        print("集成优势不足（< +0.002），不产出提交。", flush=True)

    (OUT / "ens.json").write_text(json.dumps(
        {"groupkfold_acc": {str(k): round(v, 5) for k, v in acc.items()}, "best_w_v1": bw,
         "gain_over_best_single": round(gain, 5), "total_s": round(time.time() - t0, 1)},
        indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
