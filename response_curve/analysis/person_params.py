"""Compare per-person s and k with observed behavior in the hold-out analysis.

Usage: python person_params.py DATASET LSTM_COMPARE_DIR BACKBONE_DIR OUT
"""

import glob
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
from scipy import stats

npz, r7, rbb, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
z = np.load(npz)
parts = [str(p).split('_')[0] for p in z['participants']]
X = z['X']
y = np.where(z['y_mask'] == 1, z['y'], np.nan)
t = z['t_intervention_day']
THR = 0.10  # Threshold for a meaningful reduction: 10% below preintervention.

# ---- observed response (no model): 79 participants.
R = []
for i, p in enumerate(parts):
    if p == 'p161':
        continue
    base = (t[i] < 0) & (z['y_mask'][i] == 1)
    Xb = X[i][base]
    b = np.nanmean(y[i][base])
    r = lambda a, c: np.nanmean(y[i][(t[i] >= a) & (t[i] <= c)]) / b
    use, sess = np.nansum(Xb[..., 0]), np.nansum(Xb[..., 1])
    R.append(
        dict(
            participant=p,
            b_min=b,
            early_reduction=1 - r(0, 6),
            mid_reduction=1 - r(7, 13),
            late_reduction=1 - r(14, 20),
            sessions_per_day=sess / Xb.shape[0],
            short_check_ratio=np.nansum(Xb[..., 2]) / max(sess, 1),
            hedonic_share=np.nansum(Xb[..., 3]) / use,
            night_share=np.nansum(Xb[:, 0:6, 0]) / use,
        )
    )
R = pd.DataFrame(R)
R['observed_type'] = np.select(
    [R.early_reduction < THR, R.late_reduction >= R.early_reduction / 2],
    ['Nonresponder', 'Sustained responder'],
    'Fading responder',
)
R.round(4).to_csv(out / 'observed_response_79.csv', index=False, encoding='utf-8-sig')
assoc = []
for v in ['b_min', 'sessions_per_day', 'short_check_ratio', 'hedonic_share', 'night_share']:
    for o in ['early_reduction', 'late_reduction']:
        s_ = stats.spearmanr(R[v], R[o])
        assoc.append(dict(baseline_feature=v, outcome=o, rho=s_.statistic, p=s_.pvalue))
pd.DataFrame(assoc).round(4).to_csv(out / 'baseline_features_vs_response_79.csv', index=False)

# ---- model s, k (19 test participants).
d = pd.read_csv(r7 / 'lstm_dynamics' / 'predictions.csv').rename(
    columns={'lstm_dynamics_s_frac': 's', 'lstm_dynamics_k': 'k'}
)
val = []
for tc in sorted(d.cutoff_t.unique()):
    m = d[d.cutoff_t == tc].groupby('participant')[['s', 'k']].mean().join(R.set_index('participant'))
    val.append(
        dict(
            cutoff_t=tc,
            rho_s_early=stats.spearmanr(m.s, m.early_reduction).statistic,
            rho_k_late=stats.spearmanr(m.k, m.late_reduction).statistic,
            p_k_late=stats.spearmanr(m.k, m.late_reduction).pvalue,
            rho_k_fade=stats.spearmanr(m.k, m.early_reduction - m.late_reduction).statistic,
        )
    )
V = pd.DataFrame(val)
V.round(4).to_csv(out / 'param_validity_by_cutoff.csv', index=False)


def agg(tc):
    g = d[d.cutoff_t == tc].groupby('participant')[['s', 'k']]
    a = g.mean().join(g.std(), rsuffix='_sd')
    a.columns = [f'{c}_t{tc}' for c in a.columns]
    return a


# T17: last origin available for each person (at most 17; earlier if there are missing days).
last = d.groupby('participant').cutoff_t.max()
dl = d[d.cutoff_t == d.participant.map(last)]
g = dl.groupby('participant')[['s', 'k']]
aL = g.mean().join(g.std(), rsuffix='_sd')
aL.columns = [f'{c}_t17' for c in aL.columns]
aL['last_cutoff_t'] = last
P = agg(6).join(aL).join(R.set_index('participant'))
P['half_life_t17_days'] = np.log(2) / P['k_t17']
P['model_type_t17'] = np.select(
    [P.s_t17 < THR, P.half_life_t17_days >= 7],
    ['low response', 'slow recovery (sustained)'],
    'fast recovery (fading)',
)
P.reset_index().round(4).to_csv(out / 'person_params_test19.csv', index=False, encoding='utf-8-sig')

# ---- identifiability: with/without consistency loss, per backbone.
idr = []
for name, f, col in [
    ('LSTM Eq.(1) + consistency loss', r7 / 'lstm_dynamics' / 'predictions.csv', 'lstm_dynamics'),
    ('LSTM Eq.(1) only', r7 / 'lstm_dyn_noC' / 'predictions.csv', 'lstm_dyn_noC'),
] + [
    (f'{bb} Eq.(1) only', Path(f), f'{bb}_dynamics')
    for f in sorted(glob.glob(str(rbb / '*' / 'predictions.csv')))
    for bb in [Path(f).parent.name.split('_')[0]]
    if f'{bb}_dynamics_s_frac' in pd.read_csv(f, nrows=1).columns
]:
    q = pd.read_csv(f)
    q = q[q.cutoff_t == 6].groupby('participant')[[col + '_s_frac', col + '_k']].mean()
    q.columns = ['s', 'k']
    q = q.join(R.set_index('participant'))
    idr.append(
        dict(
            model=name,
            s_median=q.s.median(),
            s_range=f'{q.s.min():.2f}-{q.s.max():.2f}',
            k_median=q.k.median(),
            rho_s_k=stats.spearmanr(q.s, q.k).statistic,
            rho_s_early_obs=stats.spearmanr(q.s, q.early_reduction).statistic,
        )
    )
pd.DataFrame(idr).drop_duplicates('model').round(3).to_csv(
    out / 'param_identifiability.csv', index=False, encoding='utf-8-sig'
)

# ---- figure
plt.rcParams.update(
    {
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#9c9c9c',
        'axes.labelcolor': '#333333',
        'xtick.color': '#555555',
        'ytick.color': '#555555',
        'axes.unicode_minus': False,
    }
)
C = {
    'Nonresponder': ('#257de0', 'o'),
    'Fading responder': ('#f47230', '^'),
    'Sustained responder': ('#00b894', 's'),
}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1.1, 1.1, 0.9]})
a = ax[0]
for k_, (c, mk) in C.items():
    s_ = R[R.observed_type == k_]
    a.scatter(
        100 * s_.early_reduction,
        100 * s_.late_reduction,
        s=34,
        c=c,
        marker=mk,
        edgecolors='white',
        linewidths=1,
        label=f'{k_} (n={len(s_)})',
        zorder=3,
    )
lim = [-45, 70]
a.plot(lim, lim, color='#bbbbbb', lw=1, ls='--', zorder=1)
a.axvline(10, color='#bbbbbb', lw=1, zorder=1)
a.axhline(0, color='#dddddd', lw=1, zorder=0)
a.set_xlim(lim)
a.set_ylim(lim)
a.set_xlabel('Early reduction, intervention days 0-6 (%)')
a.set_ylabel('Late reduction, intervention days 14-20 (%)')
a.set_title('A. Observed response types (n=79)', loc='left', fontsize=10, fontweight='bold')
a.legend(frameon=False, fontsize=8, loc='upper left')
a.text(68, 30, 'Above dashed line: reduction maintained', fontsize=7, color='#777777', ha='right')
a = ax[1]
for k_, (c, mk) in C.items():
    s_ = P[P.observed_type == k_]
    a.scatter(
        100 * s_.s_t17,
        s_.half_life_t17_days,
        s=40,
        c=c,
        marker=mk,
        edgecolors='white',
        linewidths=1,
        label=k_,
        zorder=3,
    )
a.set_yscale('log')
a.set_yticks([2, 3, 5, 7, 10, 20, 40])
a.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.axhline(7, color='#bbbbbb', lw=1, ls='--')
a.axvline(10, color='#bbbbbb', lw=1)
a.set_xlabel('Model-estimated initial reduction s (% of preintervention)')
a.set_ylabel('Half-life ln2 / k (days, log scale)')
a.set_title(
    'B. Model s and half-life (19 test participants, last origin)', loc='left', fontsize=10, fontweight='bold'
)
a.legend(frameon=False, fontsize=8, title='Observed type', title_fontsize=8)
a = ax[2]
a.plot(
    V.cutoff_t, V.rho_s_early, color='#257de0', lw=2, marker='o', ms=4, label='s vs observed early reduction'
)
a.plot(
    V.cutoff_t,
    -V.rho_k_late,
    color='#f47230',
    lw=2,
    marker='^',
    ms=4,
    label='k vs observed late rebound\n(-1 x rho of k and late reduction)',
)
a.axhline(0, color='#dddddd', lw=1)
a.set_ylim(-0.2, 1)
a.set_xlabel('Forecast origin (days since intervention start)')
a.set_ylabel('Spearman rho')
a.set_title('C. Validity by length of observation', loc='left', fontsize=10, fontweight='bold')
a.legend(frameon=False, fontsize=7.5, loc='lower right')
fig.tight_layout()
fig.savefig(out / 'fig_person_dynamics.png', dpi=200)
print(V.round(2).to_string())
print(pd.read_csv(out / 'param_identifiability.csv').to_string())
print(
    P[
        [
            's_t6',
            'k_t6',
            's_t17',
            'k_t17',
            'half_life_t17_days',
            'early_reduction',
            'late_reduction',
            'observed_type',
            'model_type_t17',
        ]
    ]
    .round(2)
    .to_string()
)
print(R.observed_type.value_counts())
print(pd.crosstab(P.observed_type, P.model_type_t17))
