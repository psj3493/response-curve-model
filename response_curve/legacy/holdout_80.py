"""Run the first person-level hold-out with the original models.

Usage: python holdout_80.py CORE_DIR DATASET OUT
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument('code')
ap.add_argument('data')
ap.add_argument('out')
ap.add_argument('--exclude', default='p161')
ap.add_argument('--n-train', type=int, default=60)
ap.add_argument('--split-seed', type=int, default=0)
ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--epochs', type=int, default=100)
A = ap.parse_args()
sys.path.insert(0, A.code)
import train_dynamics as td
import vanilla_lstm as vl

out = Path(A.out)
out.mkdir(parents=True, exist_ok=True)
z = np.load(A.data)
parts = [str(p).split('_')[0] for p in z['participants']]
data = td.load_npz(A.data)
H = data['H']
N = len(parts)
keep = [i for i in range(N) if parts[i] not in A.exclude.split(',')]
perm = np.random.RandomState(A.split_seed).permutation(keep)
train_p, test_p = sorted(perm[: A.n_train].tolist()), sorted(perm[A.n_train :].tolist())
json.dump(
    dict(
        train=[parts[i] for i in train_p],
        test=[parts[i] for i in test_p],
        excluded=A.exclude,
        split_seed=A.split_seed,
        epochs=A.epochs,
        seeds=A.seeds,
    ),
    open(out / 'split.json', 'w'),
    ensure_ascii=False,
    indent=1,
)
rows = td.build_samples(data, H)
assert all(r['c'] >= vl.LOOKBACK - 1 for r in rows)
tr = np.array([j for j, r in enumerate(rows) if r['i'] in train_p])
te = np.array([j for j, r in enumerate(rows) if r['i'] in test_p])
print(
    f'train {len(train_p)} participants {len(tr)} samples / test {len(test_p)} participants {len(te)} samples / excluded {A.exclude}',
    flush=True,
)
cfg = argparse.Namespace(
    epochs=A.epochs, patience=10**9, batch=64, lr=3e-3, wd=1e-4, hidden=32, lambda_c=1.0, lambda_k=0.0
)


def vanilla_fixed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    items = vl.windows(data, H, train_p)
    X = data['X']
    S = X.shape[2]
    flat = X[train_p].reshape(-1, X.shape[-1])
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0)
    sd[sd < 1e-6] = 1
    Xn = np.nan_to_num((X - mu) / sd)
    ys = np.array([t[2] for t in items])
    ym, ysd = ys.mean(), ys.std() + 1e-6
    xtr = vl.tensor_x(Xn, items, S)
    ytr = torch.tensor((ys - ym) / ysd, dtype=torch.float32)
    m = vl.VanillaLSTM(X.shape[-1], cfg.hidden)
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    for ep in range(A.epochs):
        m.train()
        p = np.random.permutation(len(items))
        for s in range(0, len(p), cfg.batch):
            b = p[s : s + cfg.batch]
            loss = ((m(xtr[b]) - ytr[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
    m.eval()
    with torch.no_grad():
        return m(vl.tensor_x(Xn, [(rows[j]['i'], rows[j]['c']) for j in te], S)).numpy() * ysd + ym, len(
            items
        )


P = []
for seed in range(A.seeds):
    res = {}
    for mode in ('direct', 'dynamics'):
        model, bt = td.fit(data, rows, tr, np.array([], int), mode, cfg, seed)
        res[mode] = td.predict(model, bt, te)
    van, nwin = vanilla_fixed(seed)
    for n, j in enumerate(te):
        r = rows[j]
        cf, cs, ck = td.curve_fit_pred(r)
        P.append(
            dict(
                seed=seed,
                participant=parts[r['i']],
                cutoff_t=r['t_cut'],
                target_t=r['t_tgt'],
                main=r['main'],
                b=r['b'],
                y=r['y'],
                baseline_mean=r['b'],
                last3_mean=r['last3'],
                curve_fit=cf,
                vanilla_lstm=float(van[n]),
                nn_direct=float(res['direct']['pred'][n]),
                nn_dynamics=float(res['dynamics']['pred'][n]),
                s_frac=float(res['dynamics']['s_frac'][n]),
                k=float(res['dynamics']['k'][n]),
            )
        )
    print(f'seed {seed} done (vanilla training windows: {nwin})', flush=True)
P = pd.DataFrame(P)
P.to_csv(out / 'predictions.csv', index=False)
M = []
for subset, Q in (('all', P), ('main', P[P.main == 1])):
    for m in ['baseline_mean', 'last3_mean', 'curve_fit', 'vanilla_lstm', 'nn_direct', 'nn_dynamics']:
        for seed, g in Q.groupby('seed'):
            e = g[m] - g['y']
            M.append(
                dict(
                    subset=subset,
                    model=m,
                    seed=seed,
                    n=len(g),
                    MSE=(e**2).mean(),
                    RMSE=math.sqrt((e**2).mean()),
                    MAE=e.abs().mean(),
                    rel_MAE=(e.abs() / g.b).mean(),
                )
            )
M = pd.DataFrame(M)
M.to_csv(out / 'metrics_by_seed.csv', index=False)
S = M.groupby(['subset', 'model'])[['n', 'MSE', 'RMSE', 'MAE', 'rel_MAE']].agg(['mean', 'std']).round(3)
S.to_csv(out / 'metrics_summary.csv')
pd.set_option('display.width', 200)
print(S.to_string())
