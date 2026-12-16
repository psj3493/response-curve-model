"""Classify observed response types, test the intervention effect, and compare s and k between types.

Usage: python type_analysis.py DATASET PREDICTION_DIR OUT
"""

import itertools
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
from pathlib import Path

import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

npz, res, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
COL = sys.argv[4] if len(sys.argv) > 4 else 'gru_dyncons'  # prediction column prefix holding s, k
out.mkdir(parents=True, exist_ok=True)
z = np.load(npz)
parts = [str(p).split('_')[0] for p in z['participants']]
y = np.where(z['y_mask'] == 1, z['y'], np.nan)
t = z['t_intervention_day']
keep = [i for i, p in enumerate(parts) if p != 'p161']
PER = {'baseline': (-14, -1), 'early': (0, 6), 'mid': (7, 13), 'late': (14, 20), 'intervention': (0, 20)}
rows, daily = [], []
for i in keep:
    m = {k: np.nanmean(y[i][(t[i] >= a) & (t[i] <= b)]) for k, (a, b) in PER.items()}
    rows.append(dict(participant=parts[i], **{f'{k}_min': v for k, v in m.items()}))
    for d in range(y.shape[1]):
        if not np.isnan(y[i, d]):
            per = next(k for k in ['baseline', 'early', 'mid', 'late'] if PER[k][0] <= t[i, d] <= PER[k][1])
            daily.append(dict(participant=parts[i], period=per, minutes=y[i, d], weekday=d % 7))
R = pd.DataFrame(rows)
Dd = pd.DataFrame(daily)
for k in ['early', 'mid', 'late', 'intervention']:
    R[f'{k}_red'] = 1 - R[f'{k}_min'] / R.baseline_min


def classify(df, thr=0.10, keep_ratio=0.5):
    return np.select(
        [df.early_red < thr, df.late_red >= keep_ratio * df.early_red],
        ['Nonresponder', 'Sustained responder'],
        'Fading responder',
    )


R['type'] = classify(R)
R.round(4).to_csv(out / 'person_periods_79.csv', index=False, encoding='utf-8-sig')

# (1) sensitivity
sens = []
for thr, kr in itertools.product([0.05, 0.10, 0.15, 0.20], [1 / 3, 1 / 2, 2 / 3]):
    c = pd.Series(classify(R, thr, kr)).value_counts()
    sens.append(
        dict(
            initial_threshold=f'{int(thr * 100)}%',
            keep_ratio=f'{kr:.2f}',
            Nonresponder=c.get('Nonresponder', 0),
            Fading_responder=c.get('Fading responder', 0),
            Sustained_responder=c.get('Sustained responder', 0),
            fading_share_among_responders=c.get('Fading responder', 0)
            / max(1, c.get('Fading responder', 0) + c.get('Sustained responder', 0)),
        )
    )
S = pd.DataFrame(sens)
S.round(3).to_csv(out / 'sensitivity_types.csv', index=False, encoding='utf-8-sig')
# Alternative definition: absolute late-reduction criterion (sustained if late reduction >= the initial threshold).
alt = pd.Series(
    np.select(
        [R.early_red < 0.10, R.late_red >= 0.10], ['Nonresponder', 'Sustained responder'], 'Fading responder'
    )
).value_counts()


# (2) significance of the intervention effect (person-level paired comparison + mixed-effects model).
def paired(a, b):
    d = a - b
    w = stats.wilcoxon(a, b)
    tt = stats.ttest_rel(a, b)
    return dict(
        n=len(d),
        mean_base=a.mean(),
        mean_cmp=b.mean(),
        mean_diff_min=d.mean(),
        median_pct_reduction=None,
        t=tt.statistic,
        p_t=tt.pvalue,
        W=w.statistic,
        p_wilcoxon=w.pvalue,
        cohen_dz=d.mean() / d.std(ddof=1),
        n_decreased=int((d > 0).sum()),
    )


eff = []
for grp, Q in [('All', R)] + [
    (k, R[R.type == k]) for k in ['Nonresponder', 'Fading responder', 'Sustained responder']
]:
    for per in ['early', 'mid', 'late', 'intervention']:
        r = paired(Q.baseline_min.values, Q[f'{per}_min'].values)
        r.update(group=grp, period=per, median_pct_reduction=100 * Q[f'{per}_red'].median())
        eff.append(r)
E = pd.DataFrame(eff)[
    [
        'group',
        'period',
        'n',
        'mean_base',
        'mean_cmp',
        'mean_diff_min',
        'median_pct_reduction',
        't',
        'p_t',
        'W',
        'p_wilcoxon',
        'cohen_dz',
        'n_decreased',
    ]
]
E.round(4).to_csv(out / 'intervention_effect_paired.csv', index=False, encoding='utf-8-sig')
Dd['period'] = pd.Categorical(Dd.period, ['baseline', 'early', 'mid', 'late'])
lmm = smf.mixedlm('minutes ~ C(period) + C(weekday)', Dd, groups=Dd.participant).fit(reml=True)
L = pd.DataFrame(dict(coef=lmm.params, se=lmm.bse, z=lmm.tvalues, p=lmm.pvalues)).loc[
    lambda x: x.index.str.contains('period')
]
L.index = L.index.str.replace(r'C\(period\)\[T\.(\w+)\]', r'\1 vs baseline', regex=True)
L.round(4).to_csv(out / 'intervention_effect_lmm.csv', encoding='utf-8-sig')


# (3) s, k by response type.
def load(f, split):
    d = pd.read_csv(f).rename(columns={f'{COL}_s_frac': 's', f'{COL}_k': 'k'})
    return d.assign(split=split)


CV = not (
    res / 'predictions_train.csv'
).exists()  # Cross-validation results (all out-of-sample) have no train file.
A = pd.concat(
    [load(res / 'predictions.csv', 'test')] + ([] if CV else [load(res / 'predictions_train.csv', 'train')])
)
last = A.groupby('participant').cutoff_t.max()
g6 = (
    A[A.cutoff_t == 6]
    .groupby(['participant', 'split'])[['s', 'k']]
    .mean()
    .reset_index()
    .rename(columns={'s': 's_t6', 'k': 'k_t6'})
)
gL = (
    A[A.cutoff_t == A.participant.map(last)]
    .groupby('participant')[['s', 'k']]
    .mean()
    .rename(columns={'s': 's_last', 'k': 'k_last'})
)
K = g6.merge(gL, on='participant').merge(
    R[['participant', 'type', 'early_red', 'late_red', 'baseline_min']], on='participant'
)
K['half_life_last'] = np.log(2) / K.k_last
K.round(4).to_csv(out / 'person_sk_79.csv', index=False, encoding='utf-8-sig')
VAL = []
for tc in sorted(A.cutoff_t.unique()):
    m = A[A.cutoff_t == tc].groupby('participant')[['s', 'k']].mean().join(R.set_index('participant'))
    VAL.append(
        dict(
            cutoff_t=tc,
            n=len(m),
            rho_s_early=stats.spearmanr(m.s, m.early_red).statistic,
            p_s_early=stats.spearmanr(m.s, m.early_red).pvalue,
            rho_k_late=stats.spearmanr(m.k, m.late_red).statistic,
            p_k_late=stats.spearmanr(m.k, m.late_red).pvalue,
        )
    )
pd.DataFrame(VAL).round(4).to_csv(out / 'param_validity_by_cutoff.csv', index=False)
TY = ['Nonresponder', 'Fading responder', 'Sustained responder']


def group_test(df, var):
    gs = [df[df.type == g][var].dropna() for g in TY]
    H = stats.kruskal(*gs)
    n = sum(len(x) for x in gs)
    eps2 = (H.statistic - len(gs) + 1) / (n - len(gs))
    res_ = dict(
        variable=var,
        n=n,
        **{f'{g}_median': x.median() for g, x in zip(TY, gs)},
        **{f'{g}_IQR': f'{x.quantile(0.25):.3f}-{x.quantile(0.75):.3f}' for g, x in zip(TY, gs)},
        H=H.statistic,
        p_KW=H.pvalue,
        epsilon2=eps2,
    )
    pw = []
    for (a, ga), (b, gb) in itertools.combinations(zip(TY, gs), 2):
        u = stats.mannwhitneyu(ga, gb)
        pw.append((f'{a} vs {b}', u.pvalue, 1 - 2 * u.statistic / (len(ga) * len(gb))))
    ps = np.array([p for _, p, _ in pw])
    order = np.argsort(ps)
    adj = np.empty(3)
    for r_, j in enumerate(order):
        adj[j] = min(1, ps[j] * (3 - r_))
    adj = np.maximum.accumulate(adj[order])[np.argsort(order)]  # Holm
    for (name, p, rb), pa in zip(pw, adj):
        res_[f'{name} p_holm'] = pa
        res_[f'{name} r_rb'] = rb
    return res_


G = []
for scope, df in (
    [('79 participants (5-fold CV, all out-of-sample)', K)]
    if CV
    else [
        ('79 participants (60 training in-sample + 19 test)', K),
        ('19 test participants (out-of-sample)', K[K.split == 'test']),
    ]
):
    for v in ['s_t6', 'k_t6', 's_last', 'k_last', 'half_life_last']:
        G.append(dict(scope=scope, **group_test(df, v)))
G = pd.DataFrame(G)
G.round(4).to_csv(out / 'sk_by_type_tests.csv', index=False, encoding='utf-8-sig')
# Sensitivity: do the s, k differences between types persist when the thresholds change?
SS = []
for thr, kr in itertools.product([0.05, 0.10, 0.15], [1 / 3, 1 / 2, 2 / 3]):
    df = K.drop(columns='type').merge(
        R.assign(type=classify(R, thr, kr))[['participant', 'type']], on='participant'
    )
    for v in ['s_t6', 'k_last']:
        r_ = group_test(df, v)
        SS.append(
            dict(
                initial_threshold=f'{int(thr * 100)}%',
                keep_ratio=f'{kr:.2f}',
                variable=v,
                p_KW=r_['p_KW'],
                epsilon2=r_['epsilon2'],
                **{f'{g}_median': r_[f'{g}_median'] for g in TY},
            )
        )
pd.DataFrame(SS).round(4).to_csv(out / 'sk_by_type_sensitivity.csv', index=False, encoding='utf-8-sig')

# Figure.
plt.rcParams.update(
    {
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#9c9c9c',
        'axes.unicode_minus': False,
    }
)
C = {'Nonresponder': '#257de0', 'Fading responder': '#f47230', 'Sustained responder': '#00b894'}
MK = {'Nonresponder': 'o', 'Fading responder': '^', 'Sustained responder': 's'}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), gridspec_kw={'width_ratios': [1.2, 1, 1]})
a = ax[0]
# Weekly means (2 preintervention weeks + 3 intervention weeks) as % of each person's preintervention mean b, with a between-person 95% CI (t) band.
WK = [(-14, -8), (-7, -1), (0, 6), (7, 13), (14, 20)]


def weekly(Q):
    M = np.array(
        [
            [
                np.nanmean(y[parts.index(p)][(t[parts.index(p)] >= lo) & (t[parts.index(p)] <= hi)])
                / b0
                * 100
                for lo, hi in WK
            ]
            for p, b0 in zip(Q.participant, Q.baseline_min)
        ]
    )
    m = np.nanmean(M, 0)
    se = np.nanstd(M, 0, ddof=1) / np.sqrt(len(M))
    h = stats.t.ppf(0.975, len(M) - 1) * se
    return m, m - h, m + h


xs = np.arange(5)
a.axvspan(-0.5, 1.5, color='#f2f2f2', zorder=0)
a.text(0.5, 131, 'Preintervention', ha='center', fontsize=8, color='#555555')
a.text(3, 131, 'Intervention', ha='center', fontsize=8, color='#555555')
a.axhline(100, color='#555555', lw=1.2, ls='--', zorder=1)
for g in TY:
    Q = R[R.type == g]
    m, lo, hi = weekly(Q)
    a.fill_between(xs, lo, hi, color=C[g], alpha=0.15, lw=0, zorder=2)
    a.plot(xs, m, color=C[g], lw=2, marker=MK[g], ms=6, label=f'{g} (n={len(Q)})', zorder=3)
a.set_xticks(xs, ['-2 wk', '-1 wk', '1 wk', '2 wk', '3 wk'])
a.set_xlim(-0.5, 4.5)
a.set_ylim(55, 135)
a.set_ylabel('Usage relative to preintervention mean (%)')
a.legend(frameon=False, fontsize=8, loc='lower left')
a.set_title('A. Weekly usage by type (mean, 95% CI)', loc='left', fontsize=10, fontweight='bold')
rng = np.random.RandomState(0)
for a, v, lab, ttl in [
    (ax[1], 's_t6', 's (origin = intervention day 6)', 'B. Initial response size s'),
    (ax[2], 'half_life_last', 'Half-life (days, log scale)', 'C. Recovery half-life ln2 / k'),
]:
    for j, g in enumerate(TY):
        Q = K[K.type == g]
        for sp, fc in [('train', C[g]), ('test', 'white')]:
            q = Q[Q.split == sp]
            a.scatter(
                j + rng.uniform(-0.18, 0.18, len(q)),
                q[v],
                s=22,
                marker=MK[g],
                facecolors=fc,
                edgecolors=C[g],
                linewidths=1.2,
                zorder=3,
            )
        a.hlines(Q[v].median(), j - 0.3, j + 0.3, color='#333333', lw=2, zorder=4)
    a.set_xticks(range(3), TY)
    a.set_ylabel(lab)
    a.set_title(ttl, loc='left', fontsize=10, fontweight='bold')
ax[2].set_yscale('log')
ax[2].set_yticks([1, 2, 5, 10, 20, 50, 100])
ax[2].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.tight_layout()
fig.savefig(out / 'fig_types_sk.png', dpi=200)

pd.set_option('display.width', 250)
print(S.round(2).to_string(index=False))
print('Alternative definition (sustained if late reduction >= 10%):', alt.to_dict())
print(E[E.period.isin(['early', 'late', 'intervention'])].round(3).to_string(index=False))
print(L.round(4))
print(
    G[
        [
            'scope',
            'variable',
            'Nonresponder_median',
            'Fading responder_median',
            'Sustained responder_median',
            'H',
            'p_KW',
            'epsilon2',
        ]
        + [c for c in G.columns if 'p_holm' in c]
    ]
    .round(3)
    .to_string(index=False)
)
print(pd.read_csv(out / 'sk_by_type_sensitivity.csv').round(3).to_string(index=False))
