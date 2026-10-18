#!/usr/bin/env python3
"""Conser-vision：换更强图像骨干 CLIP ViT-L/14 提特征 + 逻辑回归（拾海 2026-10-06）"""
from pathlib import Path
import json, numpy as np, pandas as pd, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
D, CACHE = ROOT/"data"/"conservision", ROOT/"emb_cache"
CACHE.mkdir(exist_ok=True)
tr = pd.read_csv(D/"train_features.csv"); te = pd.read_csv(D/"test_features.csv")
lab = pd.read_csv(D/"train_labels.csv"); fmt = pd.read_csv(D/"submission_format.csv")
CLS = [c for c in fmt.columns if c != "id"]
m = tr.merge(lab, on="id")
NAME = "openai/clip-vit-large-patch14"
print(f"[{NAME}] 加载 …", flush=True)
model = CLIPModel.from_pretrained(NAME).eval()
proc = CLIPProcessor.from_pretrained(NAME)

def path_of(split, fid):
    for p in (D/f"{split}_features"/f"{split}_features"/f"{fid}.jpg", D/f"{split}_features"/f"{fid}.jpg"):
        if p.exists(): return p
    return D/f"{split}_features"/f"{fid}.jpg"

def embed(ids, split, cache, batch=16):
    cache = CACHE/cache
    done = np.load(cache) if cache.exists() else np.zeros((0, 768), dtype="float32")
    start = len(done)
    if start >= len(ids):
        print(f"  {split} 命中缓存 {done.shape}", flush=True); return done
    out = [done] if start else []
    with torch.no_grad():
        for i in range(start, len(ids), batch):
            imgs = []
            for fid in ids[i:i+batch]:
                try: imgs.append(Image.open(path_of(split, fid)).convert("RGB"))
                except Exception: imgs.append(Image.new("RGB", (224,224)))
            e = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
            if not hasattr(e, "norm"):
                po = getattr(e, "pooler_output", None)
                if po is not None:
                    e = po
                elif isinstance(e, (tuple, list)):
                    e = e[0]
                else:
                    e = e.last_hidden_state[:, 0]
            e = e/e.norm(dim=-1, keepdim=True)
            out.append(e.numpy().astype("float32"))
            if (i-start) % (batch*20) == 0:
                np.save(cache, np.concatenate(out)); print(f"  {split} {i}/{len(ids)}", flush=True)
    arr = np.concatenate(out); np.save(cache, arr); print(f"  {split} 完成 {arr.shape}", flush=True)
    return arr

Xtr = embed(m["id"].tolist(), "train", "conservision_l_train.npy")
Xte = embed(te["id"].tolist(), "test", "conservision_l_test.npy")
y = m[CLS].values.argmax(1)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
Xa, Xb, ya, yb = train_test_split(Xtr, y, test_size=0.15, random_state=0, stratify=y)
sc = StandardScaler().fit(Xa)
lls = {}
for Cv in (0.5, 1, 2, 4):
    clf = LogisticRegression(C=Cv, max_iter=3000).fit(sc.transform(Xa), ya)
    lls[Cv] = log_loss(yb, clf.predict_proba(sc.transform(Xb)), labels=list(range(len(CLS))))
best = min(lls, key=lls.get)
print(f"★ ViT-L/14 留出 logloss: " + ", ".join(f"C{k}={v:.4f}" for k,v in lls.items()) + f" ⇒ 选 C={best}", flush=True)
sc2 = StandardScaler().fit(Xtr)
clf = LogisticRegression(C=best, max_iter=4000).fit(sc2.transform(Xtr), y)
P = clf.predict_proba(sc2.transform(Xte)); P = np.clip(P,1e-9,1); P = P/P.sum(1, keepdims=True)
sub = pd.DataFrame({"id": te["id"]})
for i,c in enumerate(CLS): sub[c] = P[:, i]
out = ROOT/"out"/"conservision"/"submission_clipL.csv"; sub.to_csv(out, index=False)
(ROOT/"out"/"conservision"/"clipL_meta.json").write_text(json.dumps(
    {"model": NAME, "holdout": {str(k): v for k,v in lls.items()}, "best_C": int(best),
     "baseline_vitB": 1.0469, "lb_best": 1.5268}, ensure_ascii=False, indent=2))
print("→", out, flush=True)
