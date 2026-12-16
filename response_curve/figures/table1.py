"""Summarize preintervention characteristics by response type for Table 2.

Usage: python table1.py RUN_DIR OUT_CSV DATASET
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal

ROOT = sys.argv[1]
z = np.load(sys.argv[3], allow_pickle=True)
pid = np.array([p.split('_')[0] for p in z['participants']])
k = pid != 'p161'
X = z['X'][k]
Xm = z['X_mask'][k].astype(bool)
y = z['y'][k]
ym = z['y_mask'][k].astype(bool)
td = z['t_intervention_day'][k]
pid = pid[k]
per = pd.read_csv(f'{ROOT}/cv/types/person_periods_79.csv', encoding='utf-8-sig').set_index('participant')
f = list(z['features'])


def daysum(i):
    return np.where(Xm, X[..., i], np.nan)


use = daysum(0)
ses = daysum(1)
chk = daysum(2)
hed = daysum(3)
rows = []
for j, p in enumerate(pid):
    pre = (td[j] < 0) & ym[j]
    d = dict(participant=p, type=per.loc[p, 'type'])
    d['b'] = y[j][pre].mean()
    d['valid_pre'] = pre.sum()
    d['valid_all'] = ym[j].sum()
    S = np.nansum(ses[j], axis=1)
    C = np.nansum(chk[j], axis=1)
    H = np.nansum(hed[j], axis=1)
    U = np.nansum(use[j], axis=1)
    N = np.nansum(use[j][:, :6], axis=1)  # 0-5h night use.
    d['sessions'] = S[pre].mean()
    d['checks'] = C[pre].mean()
    d['hed_share'] = 100 * H[pre].sum() / U[pre].sum()
    d['night_share'] = 100 * N[pre].sum() / U[pre].sum()
    d['check_share'] = 100 * C[pre].sum() / S[pre].sum()
    rows.append(d)
D = pd.DataFrame(rows)


def ms(x):
    return f'{x.mean():.1f} ({x.std(ddof=1):.1f})'


out = []
for col, lab in [
    ('b', 'Preintervention daily use, min'),
    ('sessions', 'Screen sessions per day'),
    ('checks', 'Short checks (<10 s) per day'),
    ('check_share', 'Short checks, % of sessions'),
    ('hed_share', 'Hedonic app use, % of use time'),
    ('night_share', 'Night use (00:00-05:59), % of use time'),
    ('valid_pre', 'Valid preintervention days (of 14)'),
    ('valid_all', 'Valid days (of 35)'),
]:
    r = {'Characteristic': lab, 'All': ms(D[col])}
    for t in ['Nonresponder', 'Fading responder', 'Sustained responder']:
        r[t] = ms(D[D.type == t][col])
    pk = kruskal(
        *[D[D.type == t][col].values for t in ['Nonresponder', 'Fading responder', 'Sustained responder']]
    ).pvalue
    r['P'] = (
        '<.001'
        if pk < 0.001
        else (f'{pk:.3f}'[1:] if pk < 0.01 else f'{pk:.2f}'[1:] if pk < 0.995 else '>.99')
    )
    out.append(r)
T = pd.DataFrame(out)
print(T.to_string())
print(D.type.value_counts())
print('median b', D.b.median(), D.b.min(), D.b.max())
print('valid day overall %', 100 * ym.sum() / ym.size)
T.to_csv(sys.argv[2], index=False)
