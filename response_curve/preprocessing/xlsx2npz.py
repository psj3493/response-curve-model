"""Convert an Input_1h worksheet to a training dataset.

Usage: python xlsx2npz.py WORKBOOK OUT_NPZ
"""

import sys

import numpy as np
import pandas as pd

F = [
    'usage_min',
    'n_sessions',
    'n_short_checks',
    'hedonic_min',
    'tod_sin',
    'tod_cos',
    'is_weekend',
    'is_intervention',
]
src, dst = sys.argv[1], sys.argv[2]
d = pd.read_excel(src, sheet_name='Input_1h').sort_values(['id', 'study_day', 'step_in_day'])
ids = sorted(d.id.unique())
D = d.study_day.max()
X = np.full((len(ids), D, 24, len(F)), np.nan, np.float32)
xm = np.zeros((len(ids), D, 24), np.int8)
y = np.full((len(ids), D), np.nan, np.float32)
ym = np.zeros((len(ids), D), np.int8)
t = np.full((len(ids), D), np.nan, np.float32)
for i, pid in enumerate(ids):
    g = d[d.id == pid]
    for sd, gg in g.groupby('study_day'):
        X[i, sd - 1, gg.step_in_day.values - 1] = gg[F].values
        xm[i, sd - 1, gg.step_in_day.values - 1] = gg.day_ok.values
        y[i, sd - 1] = gg.y_daily_total_min.iat[0]
        ym[i, sd - 1] = int(gg.day_ok.min())
        t[i, sd - 1] = gg.t_intervention_day.iat[0]
np.savez_compressed(
    dst,
    X=X,
    X_mask=xm,
    y=y,
    y_mask=ym,
    t_intervention_day=t,
    horizon=3,
    ids=np.array(ids),
    features=np.array(F),
)
print(X.shape, np.nanmean(y), t[0, [0, -1]])
