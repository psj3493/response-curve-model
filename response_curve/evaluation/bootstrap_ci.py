"""Estimate person-level bootstrap 95% CIs for the metrics and MSE reductions.

Usage: python bootstrap_ci.py CV_DIR OUT
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
OUT = sys.argv[2]
B = 2000
rng = np.random.default_rng(20261209)


def person_stats(df):
    """df: rows of one model (cols participant, seed, y, pred). Returns dict of arrays [persons x seeds]."""
    df = df.assign(e2=(df.pred - df.y) ** 2, ape=(df.pred - df.y).abs() / df.y, y2=df.y**2)
    g = df.groupby(['participant', 'seed']).agg(
        sse=('e2', 'sum'), n=('e2', 'size'), sape=('ape', 'sum'), sy=('y', 'sum'), syy=('y2', 'sum')
    )
    return {k: g[k].unstack('seed').sort_index() for k in g.columns}


def metrics(st, W):
    """W: [B x persons] resample counts. returns arrays [B] of seed-averaged MSE, MAPE, R2."""
    agg = {k: W @ v.values for k, v in st.items()}  # [B x seeds]
    n = agg['n']
    mse = agg['sse'] / n
    mape = 100 * agg['sape'] / n
    sst = agg['syy'] - agg['sy'] ** 2 / n
    r2 = 1 - agg['sse'] / sst
    return mse.mean(1), mape.mean(1), r2.mean(1)


def run(models, people, tag):
    """models: dict name -> df. Returns tidy CI table + reduction CIs relative to proposal."""
    P = len(people)
    idx = rng.integers(0, P, size=(B, P))
    W = np.zeros((B, P))
    np.add.at(W, (np.repeat(np.arange(B), P), idx.ravel()), 1)
    W0 = np.ones((1, P))
    rows, boot = [], {}
    for name, df in models.items():
        st = person_stats(df)
        st = {k: v.reindex(people) for k, v in st.items()}
        pt = metrics(st, W0)
        bs = metrics(st, W)
        boot[name] = bs[0]
        for m, p, b in zip(['MSE', 'MAPE', 'R2'], pt, bs):
            rows.append(
                dict(
                    analysis=tag,
                    model=name,
                    metric=m,
                    estimate=p[0],
                    lo=np.percentile(b, 2.5),
                    hi=np.percentile(b, 97.5),
                )
            )
    return pd.DataFrame(rows), boot


def reductions(boot, ests, prop, refs, tag, extra=None):
    out = []
    for r in refs:
        est = 100 * (ests[r] - ests[prop]) / ests[r]
        b = 100 * (boot[r] - boot[prop]) / boot[r]
        d = dict(
            analysis=tag,
            proposal=prop,
            reference=r,
            reduction_pct=est,
            lo=np.percentile(b, 2.5),
            hi=np.percentile(b, 97.5),
        )
        if extra:
            d.update(extra)
        out.append(d)
    return out


# ---- main analysis ----
L = pd.read_csv(f'{ROOT}/eval/predictions_long.csv')
people = sorted(L.participant.unique())
models = {}
for (bb, hd), d in L.groupby(['backbone', 'head']):
    if hd == 'dynamics':
        continue
    models[f'{bb}|{hd}'] = d
ci, boot = run(models, people, 'main')
ests = {k: ci[(ci.model == k) & (ci.metric == 'MSE')].estimate.iloc[0] for k in models}
red = []
for bb in ['lstm', 'gru', 'transformer', 'tcn']:
    red += reductions(
        boot,
        ests,
        f'{bb}|dyncons',
        [f'{bb}|direct', f'{bb}|plain', 'reference|last3_mean', 'reference|baseline_mean'],
        'main',
        {'backbone': bb},
    )
allci = [ci]
allred = red

# ---- input length ----
I = pd.read_csv(f'{ROOT}/input_length/predictions_long.csv')
for Ld in [3, 5, 14]:
    m = {
        'direct': I[(I.L == Ld) & (I['head'] == 'direct')],
        'dyncons': I[(I.L == Ld) & (I['head'] == 'dyncons')],
    }
    base = I[(I.L == Ld) & (I['head'] == 'dyncons')]
    m['last3_mean'] = base.assign(pred=base.last3_mean)
    m['baseline_mean'] = base.assign(pred=base.baseline_mean)
    c, bt = run(m, people, f'inputlen_{Ld}')
    allci.append(c)
    e = {k: c[(c.model == k) & (c.metric == 'MSE')].estimate.iloc[0] for k in m}
    allred += reductions(bt, e, 'dyncons', ['direct', 'last3_mean', 'baseline_mean'], f'inputlen_{Ld}')
# 7-day = main GRU.
m7 = {
    'direct': L[(L.backbone == 'gru') & (L['head'] == 'direct')],
    'dyncons': L[(L.backbone == 'gru') & (L['head'] == 'dyncons')],
}
m7['last3_mean'] = L[(L.backbone == 'reference') & (L['head'] == 'last3_mean')]
m7['baseline_mean'] = L[(L.backbone == 'reference') & (L['head'] == 'baseline_mean')]
c, bt = run(m7, people, 'inputlen_7')
allci.append(c)
e = {k: c[(c.model == k) & (c.metric == 'MSE')].estimate.iloc[0] for k in m7}
allred += reductions(bt, e, 'dyncons', ['direct', 'last3_mean', 'baseline_mean'], 'inputlen_7')

# ---- horizon ----
H = pd.read_csv(f'{ROOT}/horizon/predictions_long.csv')
for h in [1, 3, 5, 7]:
    for sub in ['all', 'common']:
        Q = H[H.h == h] if sub == 'all' else H[(H.h == h) & (H.common.astype(str) == 'True')]
        if len(Q) == 0:
            continue
        m = {'direct': Q[Q['head'] == 'direct'], 'dyncons': Q[Q['head'] == 'dyncons']}
        base = Q[Q['head'] == 'dyncons']
        m['last3_mean'] = base.assign(pred=base.last3_mean)
        m['baseline_mean'] = base.assign(pred=base.baseline_mean)
        pp = sorted(Q.participant.unique())
        c, bt = run(m, pp, f'horizon_{h}_{sub}')
        allci.append(c)
        e = {k: c[(c.model == k) & (c.metric == 'MSE')].estimate.iloc[0] for k in m}
        allred += reductions(
            bt, e, 'dyncons', ['direct', 'last3_mean', 'baseline_mean'], f'horizon_{h}_{sub}'
        )


# ---- training settings (GRU; one setting changed at a time) ----
if os.path.exists(f'{ROOT}/training_settings/predictions_long.csv'):
    HP = pd.read_csv(f'{ROOT}/training_settings/predictions_long.csv')
    ref = HP[HP.cfg == 'ref']
    for cfg in ['lr0.001', 'lr0.01', 'hid16', 'hid64', 'lam0.3', 'lam3']:
        Q = HP[HP.cfg == cfg]
        if len(Q) == 0:
            continue
        dsrc = Q if (Q['head'] == 'direct').any() else HP[HP.cfg == 'base']
        m = {
            'direct': dsrc[dsrc['head'] == 'direct'],
            'dyncons': Q[Q['head'] == 'dyncons'],
            'last3_mean': ref[ref['head'] == 'last3_mean'],
            'baseline_mean': ref[ref['head'] == 'baseline_mean'],
        }
        c, bt = run(m, people, f'hparam_{cfg}')
        allci.append(c)
        e = {k: c[(c.model == k) & (c.metric == 'MSE')].estimate.iloc[0] for k in m}
        allred += reductions(bt, e, 'dyncons', ['direct', 'last3_mean', 'baseline_mean'], f'hparam_{cfg}')

pd.concat(allci).to_csv(f'{OUT}/bootstrap_ci_metrics.csv', index=False)
pd.DataFrame(allred).to_csv(f'{OUT}/bootstrap_ci_reduction.csv', index=False)
print('done')
