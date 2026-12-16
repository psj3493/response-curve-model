"""Score the training-setting sensitivity analysis (GRU, person-level 5-fold CV).

One setting is changed at a time from the main setting (learning rate 0.003, hidden size 32/16, lambda_c 1),
for the baseline-informed forecast (direct) and the response curve model (dyncons). lambda_c exists only in the
response curve model, so for the lambda_c settings the baseline-informed forecast of the main setting is the
comparator. DM test: person-level t test on the seed-averaged loss differential (primary) and HAC (secondary).

Usage: python evaluate_hparam.py SETTINGS_ROOT MAIN_ROOT OUT
  SETTINGS_ROOT: folders gru_<setting>_fold<k>/predictions.csv
  MAIN_ROOT: folders gru_direct_fold<k>/ and gru_dyncons_fold<k>/ of the main analysis
"""

import glob
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

hr, br, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
key = ['participant', 'cutoff_t', 'seed']
base = key + ['y', 'b', 'baseline_mean', 'last3_mean']
F = []


def add(f, cfg):
    d = pd.read_csv(f)
    for h in ('direct', 'dyncons'):
        if f'gru_{h}' in d:
            F.append(d[base + [f'gru_{h}']].rename(columns={f'gru_{h}': 'pred'}).assign(cfg=cfg, head=h))
    if cfg == 'base' and 'gru_dyncons' in d:
        for r in ('last3_mean', 'baseline_mean'):
            F.append(d[base].assign(pred=d[r], cfg='ref', head=r))


for f in glob.glob(str(hr / 'gru_*_fold*' / 'predictions.csv')):
    add(f, Path(f).parent.name.split('_')[1])
for f in glob.glob(str(br / 'gru_direct_fold*' / 'predictions.csv')) + glob.glob(
    str(br / 'gru_dyncons_fold*' / 'predictions.csv')
):
    add(f, 'base')
A = pd.concat(F, ignore_index=True).dropna(subset=['pred']).drop_duplicates(['cfg', 'head'] + key)
print(A.groupby(['cfg', 'head']).size())
common = set.intersection(*[set(map(tuple, g[key].values)) for _, g in A.groupby(['cfg', 'head'])])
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


M = A.groupby(['cfg', 'head', 'seed']).apply(met, include_groups=False).reset_index()
S = M.groupby(['cfg', 'head'])[['n', 'MSE', 'MAPE', 'R2']].agg(['mean', 'std'])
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


def dm(ref, tgt):  # d = e_ref^2 - e_tgt^2 (positive -> tgt is better).
    P = lambda c, h: A[(A.cfg == c) & (A['head'] == h)].set_index(key).sort_index()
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
    mr = ((W.r - W.y) ** 2).groupby(level=2).mean().mean()
    mt = ((W.t - W.y) ** 2).groupby(level=2).mean().mean()
    return dict(
        n_samples=n,
        n_people=len(pm),
        MSE_ref=mr,
        MSE_tgt=mt,
        reduction_pct=100 * (mr - mt) / mr,
        mean_d=ds.mean(),
        t_cluster=tc.statistic,
        p_cluster=tc.pvalue,
        DM_HAC=s,
        p_HAC=2 * stats.t.sf(abs(s), n - 1),
        people_tgt_better=int((pm > 0).sum()),
    )


R = []
for c in ['base', 'lr0.001', 'lr0.01', 'hid16', 'hid64', 'lam0.3', 'lam3']:
    if c not in set(A.cfg):
        continue
    dref = c if ((A.cfg == c) & (A['head'] == 'direct')).any() else 'base'
    R.append(
        dict(
            cfg=c,
            comparison='vs baseline-informed forecast (same setting)',
            **dm((dref, 'direct'), (c, 'dyncons')),
        )
    )
    R.append(dict(cfg=c, comparison='vs last-3-day mean', **dm(('ref', 'last3_mean'), (c, 'dyncons'))))
    R.append(
        dict(cfg=c, comparison='vs preintervention mean', **dm(('ref', 'baseline_mean'), (c, 'dyncons')))
    )
    if c != 'base':
        R.append(
            dict(
                cfg=c,
                comparison='vs response curve model (default setting)',
                **dm(('base', 'dyncons'), (c, 'dyncons')),
            )
        )
# Main-setting response curve model vs the baseline-informed forecast at its most accurate setting.
bd = S[(S['head'] == 'direct')].sort_values('MSE_mean').iloc[0].cfg
R.append(
    dict(
        cfg='base',
        comparison=f'vs most accurate baseline-informed forecast setting ({bd})',
        **dm((bd, 'direct'), ('base', 'dyncons')),
    )
)
D = pd.DataFrame(R)
D.round(4).to_csv(out / 'dm_test.csv', index=False)
pd.set_option('display.width', 250)
print(S.round(3).to_string(index=False))
print(D.round(4).to_string(index=False))
