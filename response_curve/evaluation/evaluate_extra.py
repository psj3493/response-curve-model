"""Add the simple-baseline, backbone, and consistency-loss comparisons of the manuscript.

Usage: python evaluate_extra.py EVAL_DIR
"""

import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ev = Path(sys.argv[1])
H = 3
BB = ['lstm', 'gru', 'transformer', 'tcn']
NAME = {'lstm': 'LSTM', 'gru': 'GRU', 'transformer': 'Transformer', 'tcn': 'TCN'}
key = ['participant', 'cutoff_t']
L = pd.read_csv(ev / 'predictions_long.csv')


def model(bb, head):
    """Rows of one model indexed by (participant, cutoff_t, seed)."""
    q = L[(L.backbone == bb) & (L['head'] == head)]
    return q.groupby(key + ['seed']).agg(pred=('pred', 'first'), y=('y', 'first'), main=('main', 'first'))


def person_test(target, ref, main_only=False):
    """d = e_ref^2 - e_target^2, averaged over seeds per sample, then per participant; t test on per-participant means."""
    if main_only:
        target, ref = target[target.main == 1], ref[ref.main == 1]
    d = ((ref.pred - ref.y) ** 2 - (target.pred - target.y) ** 2).dropna()
    pm = d.groupby(level=[0, 1]).mean().groupby(level=0).mean()
    t = stats.ttest_1samp(pm, 0)
    return dict(mean_d=pm.mean(), t=t.statistic, p=t.pvalue, A_better=int((pm > 0).sum()), n=len(pm)), pm


# 1. DM vs simple baselines (same procedure as evaluate_backbones.py).
def nw_var(d, lag):
    d = d - d.mean()
    n = len(d)
    v = (d @ d) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


TGT = 'dyncons'
dm = []
for bb in BB:
    for ref in ('last3_mean', 'baseline_mean'):
        Q = L[(L.backbone == bb) | ((L.backbone == 'reference') & (L['head'] == ref))]
        W = Q.pivot_table(index=['participant', 'cutoff_t', 'seed'], columns='head', values='pred').join(
            Q.groupby(['participant', 'cutoff_t', 'seed']).y.first()
        )
        W = W.dropna(subset=[ref, TGT])
        W['d'] = (W[ref] - W.y) ** 2 - (W[TGT] - W.y) ** 2
        ds = W.groupby(['participant', 'cutoff_t']).d.mean().sort_index()
        n = len(ds)
        dbar = ds.mean()
        lag = H - 1
        stat = dbar / math.sqrt(nw_var(ds.values, lag) / n)
        stat *= math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
        pm = ds.groupby(level=0).mean()
        tc = stats.ttest_1samp(pm, 0)
        dm.append(
            dict(
                backbone=bb,
                comparison=f'{ref} vs {TGT}',
                subset='all',
                n_samples=n,
                n_people=len(pm),
                mean_d=dbar,
                DM_HAC=stat,
                p_HAC=2 * stats.t.sf(abs(stat), n - 1),
                DM_cluster_t=tc.statistic,
                p_cluster=tc.pvalue,
                people_dyn_better=int((pm > 0).sum()),
            )
        )
pd.DataFrame(dm).to_csv(ev / 'dm_vs_simple_baselines.csv', index=False)

# 2. Between backbones (response curve model), ordered by MSE.
mse = {bb: ((model(bb, TGT).pred - model(bb, TGT).y) ** 2).mean() for bb in BB}
order = sorted(BB, key=mse.get)
rows = []
for j in range(1, len(order)):
    for i in range(j):
        a, b = order[i], order[j]
        r, _ = person_test(model(a, TGT), model(b, TGT))
        rows.append(dict(**r, A=NAME[a], B=NAME[b]))
pd.DataFrame(rows).to_csv(ev / 'dm_between_backbones.csv', index=False)

# 3. Ablation: consistency loss.
rows = []
for bb in BB:
    for subset in ('all', 'main'):
        r, _ = person_test(model(bb, 'dyncons'), model(bb, 'dynamics'), main_only=subset == 'main')
        rows.append(
            dict(
                **r,
                backbone=bb,
                subset=subset,
                comparison='curve only (dynamics) vs curve + consistency (dyncons)',
            )
        )
pd.DataFrame(rows).to_csv(ev / 'ablation_consistency_dm.csv', index=False)

print('written to', ev)
