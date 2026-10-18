# Energy AI Challenge - supervised baseline (PaddlePaddle only)
# Uses the labels shipped inside Train pkl (00 normal / 10 abnormal).
import os, sys, glob, pickle, random, time
import numpy as np
import paddle
import paddle.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, '..'))
os.chdir(PROJ)


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


log('cwd=', os.getcwd(), 'paddle=', paddle.__version__)

EX = 'data_extract'
allp = sorted(glob.glob(EX + '/**/*.pkl', recursive=True))
train_files = [p for p in allp if 'train' in p.lower()]
test_files = [p for p in allp if 'test' in p.lower()]
log('train pkl', len(train_files), 'test pkl', len(test_files))
if not train_files or not test_files:
    log('FATAL: run run_baseline.py first to unzip')
    sys.exit(1)

T = None


def feats(a):
    x = np.asarray(a[:, 0:7], dtype=np.float64)
    n = x.shape[0]
    f = []
    for c in range(7):
        v = x[:, c]
        f.extend([v.mean(), v.std(), v.min(), v.max(), v[-1], v[0], v.max() - v.min()])
    dsv = x[:, 3] - x[:, 4]
    dtt = x[:, 5] - x[:, 6]
    for v in (dsv, dtt):
        f.extend([v.mean(), v.std(), v.max(), v.min()])
    global T
    if T is None or len(T) != n:
        T = np.arange(n, dtype=np.float64)
        T = T - T.mean()
    denom = float((T * T).sum())
    for c in (0, 1, 2, 3, 5):
        v = x[:, c] - x[:, c].mean()
        f.append(float((T * v).sum()) / denom)
    return np.array(f, dtype=np.float32)


def load_set(paths, label=True):
    X, y = [], []
    for i, p in enumerate(paths):
        with open(p, 'rb') as f:
            item = pickle.load(f)
        X.append(feats(np.asarray(item[0], dtype=np.float64)))
        if label:
            y.append(int(str(item[1]['label'])[0]))
        if (i + 1) % 2000 == 0:
            log('  loaded', i + 1, '/', len(paths))
    X = np.nan_to_num(np.vstack(X), nan=0.0, posinf=0.0, neginf=0.0)
    return X, (np.array(y, dtype=np.float32) if label else None)


log('loading train ...')
Xtr_all, ytr_all = load_set(train_files)
log('train X', Xtr_all.shape, 'pos=', int(ytr_all.sum()), 'neg=', int((ytr_all == 0).sum()))

rng = np.random.RandomState(0)
pos = np.where(ytr_all == 1)[0]
neg = np.where(ytr_all == 0)[0]
rng.shuffle(pos)
rng.shuffle(neg)
n_pos_va = max(1, int(len(pos) * 0.2))
n_neg_va = max(1, int(len(neg) * 0.2))
va = np.concatenate([pos[:n_pos_va], neg[:n_neg_va]])
tr = np.concatenate([pos[n_pos_va:], neg[n_neg_va:]])
rng.shuffle(tr)
rng.shuffle(va)

mean = Xtr_all[tr].mean(axis=0)
std = Xtr_all[tr].std(axis=0)
Z = (Xtr_all - mean) / (std + 1e-6)


class MLP(nn.Layer):
    def __init__(self, d, h1=128, h2=64, drop=0.3):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h1), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x)


def auc_score(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(np.argsort(s)) + 1.0
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    return (order[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1)


paddle.seed(0)
np.random.seed(0)
d = Z.shape[1]
model = MLP(d)
opt = paddle.optimizer.Adam(learning_rate=1e-3, parameters=model.parameters())
lossf = nn.BCEWithLogitsLoss()
Zt = paddle.to_tensor(Z[tr], dtype='float32')
yt = paddle.to_tensor(ytr_all[tr].reshape([-1, 1]), dtype='float32')
Zv = paddle.to_tensor(Z[va], dtype='float32')
n = int(Zt.shape[0])
bs = 256
EPOCHS = 40
best_auc, best_state = 0.0, None
for ep in range(EPOCHS):
    model.train()
    perm = np.random.permutation(n)
    tot, nb = 0.0, 0
    for i in range(0, n, bs):
        b = Zt[perm[i:i + bs]]
        lb = yt[perm[i:i + bs]]
        out = model(b)
        loss = lossf(out, lb)
        loss.backward()
        opt.step()
        opt.clear_grad()
        tot += float(loss)
        nb += 1
    model.eval()
    with paddle.no_grad():
        pv = model(Zv).numpy().reshape([-1])
    a = auc_score(ytr_all[va], pv)
    if a > best_auc:
        best_auc = a
        best_state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    if (ep + 1) % 5 == 0 or ep == 0:
        log('  epoch %d/%d loss %.5f validAUC %.4f' % (ep + 1, EPOCHS, tot / max(nb, 1), a))
log('BEST validAUC %.4f' % best_auc)
if best_state is not None:
    model.set_state_dict(best_state)

log('loading Test_A ...')
Xte, _ = load_set(test_files, label=False)
Zte = (Xte - mean) / (std + 1e-6)
model.eval()
with paddle.no_grad():
    sc = model(paddle.to_tensor(Zte, dtype='float32')).numpy().reshape([-1])
log('scored', len(sc))

names = [os.path.basename(p) for p in test_files]
rows = ['file_name,score']
for nm, v in zip(names, sc):
    rows.append('%s,%.8f' % (nm, float(v)))
csv = '\n'.join(rows) + '\n'
for out in [os.path.join(HERE, 'submission2.csv'), 'submission2.csv']:
    with open(out, 'w') as f:
        f.write(csv)
    log('wrote', out, len(rows) - 1, 'rows')
log('DONE2')
