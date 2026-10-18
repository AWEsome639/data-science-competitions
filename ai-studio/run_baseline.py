# Energy AI Challenge - anomaly detection baseline (PaddlePaddle only)
# Runs in AI Studio cloud project 10745504. ASCII-only on purpose.
import os, sys, glob, pickle, random, time
import numpy as np
import paddle
import paddle.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, '..'))
os.chdir(PROJ)


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


log('cwd=', os.getcwd(), 'paddle=', paddle.__version__, 'numpy=', np.__version__)

EX = 'data_extract'
if not os.path.isdir(EX):
    os.makedirs(EX)
for z in ['data/data168245/Train.zip', 'data/data168245/Test_A.zip']:
    if os.path.isfile(z):
        log('unzip', z)
        rc = os.system('unzip -q -o "%s" -d "%s"' % (z, EX))
        log('  rc=', rc)
    else:
        log('MISSING', z)

allp = sorted(glob.glob(EX + '/**/*.pkl', recursive=True))
train_files = [p for p in allp if 'train' in p.lower()]
test_files = [p for p in allp if 'test' in p.lower()]
if not train_files or not test_files:
    from collections import defaultdict
    g = defaultdict(list)
    for p in allp:
        g[os.path.basename(os.path.dirname(p))].append(p)
    log('groups', dict((k, len(v)) for k, v in g.items()))
    train_files, test_files = [], []
    for k, v in g.items():
        if 'train' in k.lower():
            train_files = v
        elif 'test' in k.lower():
            test_files = v
log('train pkl', len(train_files), 'test pkl', len(test_files))
if not train_files or not test_files:
    log('FATAL: pkl files not found')
    sys.exit(1)


def load_set(paths, label=True):
    base, plus, ys = [], [], []
    for i, p in enumerate(paths):
        with open(p, 'rb') as f:
            item = pickle.load(f)
        a = np.asarray(item[0], dtype=np.float32)
        row = a[-1, 0:7]
        sp = np.array([row[3] - row[4], row[5] - row[6]], dtype=np.float32)
        base.append(row)
        plus.append(np.concatenate([row, sp]))
        if label:
            ys.append(int(str(item[1]['label'])[0]))
        if (i + 1) % 2000 == 0:
            log('  loaded', i + 1, '/', len(paths))
    y = np.array(ys, dtype=np.int64) if label else None
    return np.vstack(base), np.vstack(plus), y


log('loading train ...')
Xb_tr, Xp_tr, y_tr = load_set(train_files)
log('train shapes', Xb_tr.shape, Xp_tr.shape, 'pos=', int(y_tr.sum()))

idx0 = [i for i in range(len(y_tr)) if y_tr[i] == 0]
idx1 = [i for i in range(len(y_tr)) if y_tr[i] == 1]
random.seed(0)
random.shuffle(idx0)
random.shuffle(idx1)
n_tr = max(1, len(idx0) // 4)
tr_idx = idx0[:n_tr]
te_idx = idx0[n_tr:] + idx1
y_te = y_tr[te_idx]
log('split: train', len(tr_idx), 'valid', len(te_idx), 'valid pos=', int(y_te.sum()))


class AE(nn.Layer):
    def __init__(self, d, drop_out=0.5, h1=64, h2=128):
        super(AE, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h1), nn.ReLU(), nn.Dropout(drop_out),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(drop_out),
            nn.Linear(h2, h1), nn.ReLU(), nn.Dropout(drop_out),
            nn.Linear(h1, d))

    def forward(self, x):
        return self.net(x)


def fit(Xtr, lr=0.02, epochs=20, bs=128, drop_out=0.5, seed=0):
    paddle.seed(seed)
    np.random.seed(seed)
    d = Xtr.shape[1]
    m = AE(d, drop_out)
    sched = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=lr, T_max=epochs, eta_min=lr)
    opt = paddle.optimizer.Adam(learning_rate=sched, parameters=m.parameters())
    lossf = nn.MSELoss()
    Xt = paddle.to_tensor(Xtr, dtype='float32')
    n = int(Xt.shape[0])
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(n)
        tot, nb = 0.0, 0
        for i in range(0, n, bs):
            b = Xt[perm[i:i + bs]]
            out = m(b)
            loss = lossf(out, b)
            loss.backward()
            opt.step()
            opt.clear_grad()
            tot += float(loss)
            nb += 1
        sched.step()
        log('  epoch %d/%d loss %.6f' % (ep + 1, epochs, tot / max(nb, 1)))
    return m


def recon_score(m, X):
    m.eval()
    with paddle.no_grad():
        t = paddle.to_tensor(X, dtype='float32')
        r = m(t)
        d = (t - r).numpy()
    return np.sqrt((d ** 2).sum(axis=1))


def auc_score(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(np.argsort(s)) + 1.0
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    return (order[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1)


variants = [('base7', Xb_tr), ('spread9', Xp_tr)]
results = {}
models = {}
for name, Xall in variants:
    Xtr_raw = Xall[tr_idx]
    mean = Xtr_raw.mean(axis=0)
    std = Xtr_raw.std(axis=0)
    Ztr = (Xtr_raw - mean) / (std + 1e-4)
    Zte = (Xall[te_idx] - mean) / (std + 1e-4)
    log('=== training', name, Ztr.shape)
    m = fit(Ztr)
    s = recon_score(m, Zte)
    a = auc_score(y_te, s)
    log('=== AUC', name, '%.4f' % a)
    results[name] = a
    models[name] = (m, mean, std, Xall)

best = max(results, key=lambda k: results[k])
log('BEST', best, '%.4f' % results[best])

log('loading Test_A ...')
Xb_te, Xp_te, _ = load_set(test_files, label=False)
m, mean, std, Xall = models[best]
Xte = Xb_te if best == 'base7' else Xp_te
Z = (Xte - mean) / (std + 1e-4)
sc = recon_score(m, Z)
names = [os.path.basename(p) for p in test_files]
log('test scored', len(names))

rows = ['file_name,score']
for n, v in zip(names, sc):
    rows.append('%s,%.8f' % (n, float(v)))
csv = '\n'.join(rows) + '\n'
for out in [os.path.join(HERE, 'submission.csv'), 'submission.csv']:
    with open(out, 'w') as f:
        f.write(csv)
    log('wrote', out, len(rows) - 1, 'rows')

log('DONE')
