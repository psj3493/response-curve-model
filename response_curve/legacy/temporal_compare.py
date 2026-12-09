"""Compare models on a within-person temporal split.

Usage: python temporal_compare.py CORE_DIR DATASET OUT_CSV
"""

import argparse
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
import train_dynamics as td
import vanilla_lstm as vl

data = td.load_npz(sys.argv[2])
H = data['H']
D = data['y'].shape[1]
cut = D - 7 - 1
rows = [
    r for r in td.build_samples(data, H) if r['c'] >= vl.LOOKBACK - 1
]  # Same samples as the vanilla LSTM.
tr = np.array([j for j, r in enumerate(rows) if r['c'] + H <= cut])
te = np.array([j for j, r in enumerate(rows) if r['c'] + H > cut])
print(f'train {len(tr)} / test {len(te)}  (test target days t = {[rows[j]["t_tgt"] for j in te]})')
a = argparse.Namespace(
    epochs=300, patience=30, batch=64, lr=3e-3, wd=1e-4, hidden=32, lambda_c=1.0, lambda_k=0.0
)
va = argparse.Namespace(epochs=200, patience=25, batch=64, lr=3e-3, wd=1e-4, hidden=32)
y = np.array([rows[j]['y'] for j in te])
res = []
for seed in range(5):
    out = {}
    for mode in ('direct', 'dynamics'):
        m, bt = td.fit(data, rows, tr, np.array([], int), mode, a, seed)
        out['nn_' + mode] = td.predict(m, bt, te)['pred']
    items = vl.windows(data, H, range(len(data['y'])), max_cutoff=cut)
    out['vanilla_lstm'], _ = vl.train_predict(
        data, H, items, [(rows[j]['i'], rows[j]['c']) for j in te], va, seed
    )
    out['baseline_mean'] = np.array([rows[j]['b'] for j in te])
    out['last3_mean'] = np.array([rows[j]['last3'] for j in te])
    out['curve_fit'] = np.array([td.curve_fit_pred(rows[j])[0] for j in te])
    for k, p in out.items():
        e = p - y
        res.append(
            dict(seed=seed, model=k, MSE=(e**2).mean(), RMSE=math.sqrt((e**2).mean()), MAE=abs(e).mean())
        )
R = pd.DataFrame(res)
print(
    R.groupby('model')[['MSE', 'RMSE', 'MAE']]
    .agg(['mean', 'std'])
    .round(1)
    .sort_values(('MSE', 'mean'))
    .to_string()
)
R.to_csv(sys.argv[3], index=False)
