"""Score the input-length sensitivity analysis.

Usage: python evaluate_inputlen.py LENGTH_ROOT DIRECT_ROOT DYNCONS_ROOT OUT
"""

import glob
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

lr, d7, c7, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
key = ['participant', 'cutoff_t', 'seed']
base = key + ['y', 'b', 'baseline_mean', 'last3_mean']
F = []


def add(f, L):
    d = pd.read_csv(f)
    for h in ('direct', 'dyncons'):
        if f'gru_{h}' in d:
            F.append(d[base + [f'gru_{h}']].rename(columns={f'gru_{h}': 'pred'}).assign(L=L, head=h))
    if L == 7 and 'gru_dyncons' in d:
        for r in ('last3_mean', 'baseline_mean'):
            F.append(d[base].assign(pred=d[r], L=0, head=r))


for f in glob.glob(str(lr / 'gru_in*_fold*' / 'predictions.csv')):
    add(f, int(Path(f).parent.name.split('_')[1][2:]))
for f in glob.glob(str(d7 / 'gru_direct_fold*' / 'predictions.csv')) + glob.glob(
    str(c7 / 'gru_dyncons_fold*' / 'predictions.csv')
):
    add(f, 7)
A = pd.concat(F, ignore_index=True).dropna(subset=['pred']).drop_duplicates(['L', 'head'] + key)
cnt = A.groupby(['L', 'head']).size()
print(cnt)
common = set.intersection(*[set(map(tuple, g[key].values)) for _, g in A.groupby(['L', 'head'])])
A = A[[t in common for t in map(tuple, A[key].values)]]
A.to_csv(out / 'predictions_long.csv', index=False)


def met(g):
    e = g.pred - g.y
    return pd.Series(
        dict(
            n=len(g),
            MSE=(e**2).mean(),
            MAPE=(e.abs() / g.y.abs()).mean() * 100,
            R2=1 - (e**2).sum() / ((g.y - g.y.mean()) ** 2).sum(),
        )
    )


M = A.groupby(['L', 'head', 'seed']).apply(met, include_groups=False).reset_index()
S = M.groupby(['L', 'head'])[['n', 'MSE', 'MAPE', 'R2']].agg(['mean', 'std'])
S.columns = [f'{a}_{b}' for a, b in S.columns]
S = S.reset_index()
S.round(4).to_csv(out / 'metrics_summary.csv', index=False)


def nw(d, lag):
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def dm(ref, tgt):  # Ref, tgt = (L, head); d = e_ref^2 - e_tgt^2 (positive -> tgt is better).
    P = lambda L, h: A[(A.L == L) & (A['head'] == h)].set_index(key).sort_index()
    r, t = P(*ref), P(*tgt)
    W = pd.DataFrame(dict(y=t.y, r=r.pred, t=t.pred)).dropna()
    W['d'] = (W.r - W.y) ** 2 - (W.t - W.y) ** 2
    ds = W.groupby(level=[0, 1]).d.mean().sort_index()
    n = len(ds)
    lag = 2
    s = (
        ds.mean()
        / math.sqrt(nw(ds.values, lag) / n)
        * math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
    )
    pm = ds.groupby(level=0).mean()
    tc = stats.ttest_1samp(pm, 0)
    return dict(
        n_samples=n,
        n_people=len(pm),
        mean_d=ds.mean(),
        t_cluster=tc.statistic,
        p_cluster=tc.pvalue,
        DM_HAC=s,
        p_HAC=2 * stats.t.sf(abs(s), n - 1),
        people_tgt_better=int((pm > 0).sum()),
    )


R = []
for L in (3, 5, 7, 14):
    R.append(
        dict(
            L=L,
            comparison='response curve model vs baseline-informed forecast',
            **dm((L, 'direct'), (L, 'dyncons')),
        )
    )
    R.append(
        dict(
            L=L, comparison='response curve model vs last-3-day mean', **dm((0, 'last3_mean'), (L, 'dyncons'))
        )
    )
    R.append(
        dict(
            L=L,
            comparison='response curve model vs preintervention mean',
            **dm((0, 'baseline_mean'), (L, 'dyncons')),
        )
    )
    if L != 7:
        R.append(
            dict(
                L=L,
                comparison='response curve model: this length vs 7 days',
                **dm((7, 'dyncons'), (L, 'dyncons')),
            )
        )
    if L != 7:
        R.append(
            dict(
                L=L,
                comparison='baseline-informed forecast: this length vs 7 days',
                **dm((7, 'direct'), (L, 'direct')),
            )
        )
D = pd.DataFrame(R)
D.round(4).to_csv(out / 'dm_test.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(3).to_string(index=False))
print(D.round(4).to_string(index=False))
