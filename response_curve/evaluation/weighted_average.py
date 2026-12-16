"""Compare every model with the weighted-average forecast and break down the error by response type.

Usage: python weighted_average.py EVAL_DIR MAIN_DIR TYPES_DIR
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ev, main, ty = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BB = ['lstm', 'gru', 'transformer', 'tcn']
HEADS = ['plain', 'direct', 'dyncons']
key = ['participant', 'cutoff_t']
L = pd.read_csv(ev / 'predictions_long.csv')
TYPE = pd.read_csv(ty / 'person_periods_79.csv', encoding='utf-8-sig').set_index('participant')['type']

# Test fold of each participant (the split is the same for every backbone and head).
fold_of = {}
for f in sorted(glob.glob(str(main / '*_fold*' / 'config_split.json'))):
    c = json.load(open(f))
    for p in c['test']:
        assert fold_of.get(p, c['fold']) == c['fold'], f
        fold_of[p] = c['fold']

# One row per sample with the two simple baselines.
ref = L[L.backbone == 'reference']
S = (
    ref.pivot_table(index=key, columns='head', values='pred')
    .join(ref.groupby(key)[['y', 'b']].first())
    .reset_index()
)
S['fold'] = S.participant.map(fold_of)
assert S.fold.notna().all()

# Weighted-average forecast b + alpha * (last-3-day mean - b); alpha by least squares on the training participants.
S['gap'] = S.last3_mean - S.b
S['weighted_average'] = np.nan
alphas = []
for k in sorted(S.fold.unique()):
    tr = S[S.fold != k]
    a = float((tr.gap * (tr.y - tr.b)).sum() / (tr.gap**2).sum())
    alphas.append(dict(fold=int(k), alpha=a))
    m = S.fold == k
    S.loc[m, 'weighted_average'] = S.loc[m, 'b'] + a * S.loc[m, 'gap']
pd.DataFrame(alphas).to_csv(ev / 'weighted_average_alpha.csv', index=False)
S.drop(columns='gap').to_csv(ev / 'weighted_average_predictions.csv', index=False)
print('alpha by fold:', {r['fold']: round(r['alpha'], 3) for r in alphas})

wa = S.set_index(key)
mse_wa = float(((wa.weighted_average - wa.y) ** 2).mean())

# MSE difference from the weighted-average forecast; MSE is the mean over training runs, as in Table 4.
rows = []
for bb in BB:
    for head in HEADS:
        q = L[(L.backbone == bb) & (L['head'] == head)]
        mse = q.groupby('seed').apply(lambda g: ((g.pred - g.y) ** 2).mean(), include_groups=False).mean()
        q = q.set_index(key).join(wa[['weighted_average']])
        d = ((q.pred - q.y) ** 2 - (q.weighted_average - q.y) ** 2).groupby(level=[0, 1]).mean()
        pm = d.groupby(level=0).mean()
        t = stats.ttest_1samp(pm, 0)
        dev = ((q.groupby(level=[0, 1]).pred.mean() - wa.b) / wa.b).abs().median()
        rows.append(
            dict(
                backbone=bb,
                head=head,
                MSE=mse,
                MSE_weighted_average=mse_wa,
                MSE_difference=mse - mse_wa,
                pct_difference=100 * (mse - mse_wa) / mse_wa,
                t_cluster=t.statistic,
                p_cluster=t.pvalue,
                n_people=len(pm),
                median_abs_dev_from_b=dev,
            )
        )
rows.append(
    dict(
        backbone='reference',
        head='weighted_average',
        MSE=mse_wa,
        median_abs_dev_from_b=((wa.weighted_average - wa.b) / wa.b).abs().median(),
    )
)
for b0 in ('last3_mean', 'baseline_mean'):
    d = (wa[b0] - wa.y) ** 2 - (wa.weighted_average - wa.y) ** 2
    t = stats.ttest_1samp(d.groupby(level=0).mean(), 0)
    rows.append(
        dict(
            backbone='reference',
            head=f'{b0} vs weighted_average',
            MSE=float(((wa[b0] - wa.y) ** 2).mean()),
            t_cluster=t.statistic,
            p_cluster=t.pvalue,
        )
    )
pd.DataFrame(rows).to_csv(ev / 'dm_vs_weighted_average.csv', index=False)

# MSE by observed response type: computed for each training run and then averaged (as in Table 4).
rows = []
for (bb, head, seed), g in L.groupby(['backbone', 'head', 'seed']):
    if bb == 'reference' and seed != L.seed.min():
        continue
    g = g.assign(type=g.participant.map(TYPE), e2=(g.pred - g.y) ** 2)
    for t, h in g.groupby('type'):
        rows.append(dict(backbone=bb, head=head, seed=seed, type=t, MSE=h.e2.mean(), n=len(h)))
for t, h in S.assign(type=S.participant.map(TYPE)).groupby('type'):
    rows.append(
        dict(
            backbone='reference',
            head='weighted_average',
            seed=0,
            type=t,
            MSE=((h.weighted_average - h.y) ** 2).mean(),
            n=len(h),
        )
    )
T = pd.DataFrame(rows).groupby(['backbone', 'head', 'type']).MSE.mean().unstack('type').reset_index()
T.to_csv(ev / 'mse_by_type.csv', index=False)
print(T.round(0).to_string())
