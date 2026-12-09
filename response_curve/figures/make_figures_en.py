"""Draw Figures 2, 4-8, S1, and S3 from the run outputs.

Usage: python make_figures_en.py RUN_DIR BOOT_DIR OUT DATASET
"""

import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT, BOOT, OUT, NPZ = sys.argv[1:5]
CV = f'{ROOT}/cv'
plt.rcParams.update(
    {
        'font.family': 'Liberation Sans',
        'font.size': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#888888',
        'axes.labelcolor': '#191919',
        'xtick.color': '#444444',
        'ytick.color': '#444444',
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'legend.frameon': False,
    }
)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
DARK, MID, LIGHT = '#191919', '#666666', '#bdbdbd'
TYPE_EN = {
    'Nonresponder': 'Nonresponder',
    'Fading responder': 'Fading responder',
    'Sustained responder': 'Sustained responder',
}
TYPE_COL = {'Nonresponder': BLUE, 'Fading responder': ORANGE, 'Sustained responder': AQUA}
TYPE_MK = {'Nonresponder': 'o', 'Fading responder': '^', 'Sustained responder': 's'}


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(name)


# Data ----------------
z = np.load(NPZ, allow_pickle=True)
pid = np.array([p.split('_')[0] for p in z['participants']])
keep = pid != 'p161'
y, ym, td = z['y'][keep], z['y_mask'][keep].astype(bool), z['t_intervention_day'][keep]
Xh, Xm = z['X'][keep][..., 0], z['X_mask'][keep].astype(bool)
pid = pid[keep]
per = pd.read_csv(f'{CV}/types/person_periods_79.csv', encoding='utf-8-sig').set_index('participant')
per['type_en'] = per['type'].map(TYPE_EN)
yv = np.where(ym, y, np.nan)
base = np.nanmean(np.where(td < 0, yv, np.nan), axis=1)

# Figure 1: study design and flow ----------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.2)
ax.axis('off')


def box(x, y0, w, h, txt, fc='white', ec='#000000', fs=9, bold=False):
    ax.add_patch(
        FancyBboxPatch((x, y0), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1)
    )
    ax.text(
        x + w / 2,
        y0 + h / 2,
        txt,
        ha='center',
        va='center',
        fontsize=fs,
        color=DARK,
        fontweight='bold' if bold else 'normal',
        linespacing=1.35,
    )


def arrow(x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=10, color='#000000', lw=1)
    )


box(0.1, 5.0, 4.6, 0.9, 'Adults with smartphone usage logging\nenrolled (n=80)')
arrow(2.4, 5.0, 2.4, 4.15)
box(
    5.2,
    3.75,
    4.5,
    0.85,
    'Excluded (n=1)\nDevice logging failure\n(66% mean daily capture, 1 valid day)',
    fc='white',
    ec='#000000',
    fs=8.5,
)
ax.plot([2.4, 5.2], [4.17, 4.17], color='#000000', lw=1)
box(0.1, 2.9, 4.6, 0.9, 'Analyzed (n=79)\n35 days each: 14 preintervention\n+ 21 intervention days', fs=8.5)
arrow(2.4, 2.9, 2.4, 2.25)
box(
    0.1,
    1.25,
    4.6,
    1.0,
    'Prediction samples (n=1,439)\nForecast origin τ = −1 to 17;\ntarget = daily use on day τ+3',
    fs=8.5,
)
arrow(2.4, 1.25, 2.4, 0.75)
box(
    0.1,
    0.05,
    4.6,
    0.7,
    'Participant-level 5-fold cross-validation\n(15-16 participants per test fold)',
    fs=8.5,
)
# Timeline on right.
tx0, tx1, ty = 5.2, 9.7, 1.75
ax.add_patch(
    FancyBboxPatch((tx0, ty), (tx1 - tx0) * 14 / 35, 0.45, boxstyle='square,pad=0', fc='#e9e9e9', ec='none')
)
ax.add_patch(
    FancyBboxPatch(
        (tx0 + (tx1 - tx0) * 14 / 35, ty),
        (tx1 - tx0) * 21 / 35,
        0.45,
        boxstyle='square,pad=0',
        fc='#d5e6f8',
        ec='none',
    )
)
ax.text(
    tx0 + (tx1 - tx0) * 7 / 35, ty + 0.22, 'Preintervention\n14 days', ha='center', va='center', fontsize=8
)
ax.text(
    tx0 + (tx1 - tx0) * 24.5 / 35, ty + 0.22, 'Intervention\n21 days', ha='center', va='center', fontsize=8
)
for d, lab in [(0, '−14'), (14, '0'), (35, '21')]:
    xx = tx0 + (tx1 - tx0) * d / 35
    ax.plot([xx, xx], [ty - 0.08, ty], color=MID, lw=0.8)
    ax.text(xx, ty - 0.2, lab, ha='center', va='top', fontsize=7.5, color=MID)
ax.text(
    (tx0 + tx1) / 2, ty - 0.55, 'Day relative to intervention start (t)', ha='center', fontsize=8, color=MID
)
ax.text(
    (tx0 + tx1) / 2,
    ty + 0.75,
    'Observation period per participant',
    ha='center',
    fontsize=8.5,
    color=DARK,
    fontweight='bold',
)
save(fig, 'Figure2_flow')

# Figure 2: model overview ----------------
fig = plt.figure(figsize=(7.4, 3.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.3)
ax.axis('off')
box(
    0.1,
    3.6,
    2.2,
    1.9,
    'Input: last 7 days\n7 days × 24 hours\n× 8 hourly features\n(use, sessions, checks,\nhedonic use, time, weekend,\nintervention)',
    fs=7.6,
)
box(2.6, 4.65, 2.4, 0.85, 'Day encoder\n24 hourly steps → day vector', fs=7.4)
box(2.6, 3.6, 2.4, 0.85, 'Sequence encoder\n7 day vectors → person vector', fs=7.4)
ax.text(
    3.8,
    3.4,
    'Backbone: LSTM, GRU,\nTransformer or TCN',
    ha='center',
    va='top',
    fontsize=7.3,
    color=MID,
    style='italic',
)
box(
    5.3,
    3.6,
    1.85,
    1.9,
    'Output MLP\ninputs: person vector,\nln(b/300), τ/7\n→ s (sigmoid)\n→ k (softplus)',
    fs=7.6,
)
box(
    7.45,
    3.6,
    2.2,
    1.9,
    'Response curve\nŷ(t) = b·(1 − s·e^(−kt))\nb: preintervention\n14-day mean (fixed)',
    fs=7.8,
    fc='#eaf3fc',
    ec=BLUE,
)
box(9.95, 3.6, 1.9, 1.9, 'Forecast\nŷ(τ+3)\n(daily minutes,\n3 days ahead)', fs=7.8)
for x0, x1 in [(2.3, 2.6), (5.0, 5.3), (7.15, 7.45), (9.65, 9.95)]:
    arrow(x0, 4.55, x1, 4.55)
arrow(3.8, 4.65, 3.8, 4.45)
# Loss panel.
box(5.25, 0.25, 6.6, 2.55, '', fc='#ffffff', ec='#cfcfcf')
ax.text(5.45, 2.55, 'Training loss (relative squared error)', fontsize=8.2, fontweight='bold', va='top')
ax.text(5.45, 2.15, 'Target loss: ((ŷ(τ+3) − y(τ+3)) / b)²', fontsize=7.8, va='top')
ax.text(
    5.45,
    1.8,
    'Consistency loss: mean over observed intervention days d ≤ τ\nof ((b·(1 − s·e^(−kd)) − y_d) / b)²',
    fontsize=7.8,
    va='top',
    linespacing=1.3,
)
ax.text(
    5.45,
    1.0,
    'Total = target + λc × consistency, λc = 1\nIdentifies s and k (curve must fit the observed trajectory)',
    fontsize=7.8,
    va='top',
    color=MID,
    linespacing=1.3,
)
# Mini curve.
ia = fig.add_axes([0.03, 0.06, 0.36, 0.38])
tt = np.linspace(0, 20, 200)
b0 = 1.0
ia.axhline(1, color=LIGHT, lw=1, ls='--')
ia.plot(tt, b0 * (1 - 0.3 * np.exp(-0.25 * tt)), color=BLUE, lw=2, label='fast recovery (k=0.25)')
ia.plot(tt, b0 * (1 - 0.3 * np.exp(-0.03 * tt)), color=ORANGE, lw=2, label='slow recovery (k=0.03)')
ia.set_ylim(0.62, 1.06)
ia.set_xlabel('Intervention day t', fontsize=7.5)
ia.set_ylabel('Use / b', fontsize=7.5)
ia.tick_params(labelsize=7)
ia.text(0.3, 0.665, 's = 0.3', fontsize=7, color=MID)
ia.text(20, 1.01, 'b', fontsize=7.5, color=MID, ha='right')
ia.legend(fontsize=6.8, loc='lower right')
save(fig, 'Unused_model_schematic')

# Figure 3: CV scheme ----------------
names, sizes = list('ABCDE'), [16, 16, 16, 16, 15]
fig, ax = plt.subplots(figsize=(7.4, 3.3))
ax.set_xlim(-1.6, 8.9)
ax.set_ylim(-1.0, 6.3)
ax.axis('off')
for j, (n, s) in enumerate(zip(names, sizes)):
    ax.text(j + 0.5, 5.45, f'Group {n}\n(n={s})', ha='center', va='center', fontsize=8.5)
for i in range(5):
    yy = 4 - i
    ax.text(-0.15, yy + 0.5, f'Fold {i + 1}', ha='right', va='center', fontsize=9)
    for j in range(5):
        t = i == j
        ax.add_patch(
            FancyBboxPatch(
                (j + 0.06, yy + 0.08),
                0.88,
                0.84,
                boxstyle='round,pad=0,rounding_size=0.06',
                fc=ORANGE if t else '#dce6f0',
                ec='white',
                lw=2,
            )
        )
        ax.text(
            j + 0.5,
            yy + 0.5,
            'Test' if t else 'Train',
            ha='center',
            va='center',
            fontsize=8.5,
            color='white' if t else '#33475b',
            fontweight='bold' if t else 'normal',
        )
    ax.text(
        5.15,
        yy + 0.5,
        f'train n={79 - sizes[i]} → test n={sizes[i]}',
        va='center',
        fontsize=8.5,
        color='#333333',
    )
ax.text(
    2.5,
    -0.55,
    'Pooling the diagonal test cells gives one out-of-sample prediction set for all 79 participants',
    ha='center',
    fontsize=8.5,
    color='#b4501e',
)
save(fig, 'Figure4_cv')

# Figure 4: observed usage ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
days = np.arange(-14, 21)
m, lo, hi = [], [], []
for d in days:
    v = yv[td == d]
    v = v[~np.isnan(v)]
    mu = v.mean()
    se = v.std(ddof=1) / np.sqrt(len(v))
    m.append(mu)
    lo.append(mu - 1.96 * se)
    hi.append(mu + 1.96 * se)
ax = axs[0]
ax.axvspan(-14.5, -0.5, color='#f0f0f0', lw=0)
ax.fill_between(days, lo, hi, color=BLUE, alpha=0.18, lw=0)
ax.plot(days, m, color=BLUE, lw=1.8, marker='o', ms=2.8)
ax.axvline(-0.5, color=MID, lw=0.8, ls='--')
ax.text(-7.5, 712, 'Preintervention', ha='center', fontsize=8, color=MID)
ax.text(10, 712, 'Intervention', ha='center', fontsize=8, color=MID)
ax.set_ylim(440, 730)
ax.set_xlabel('Day relative to intervention start')
ax.set_ylabel('Daily use, min (mean, 95% CI)')
ax.set_title('A  All participants (n=79)')
ax = axs[1]
wk = {'Wk −2': (-14, -8), 'Wk −1': (-7, -1), 'Wk 1': (0, 6), 'Wk 2': (7, 13), 'Wk 3': (14, 20)}
for tname in ['Nonresponder', 'Fading responder', 'Sustained responder']:
    ids = per.index[per.type_en == tname]
    rows = np.isin(pid, ids)
    vals = []
    for a, bnd in wk.values():
        mm = np.where((td >= a) & (td <= bnd), yv, np.nan)[rows]
        vals.append(100 * np.nanmean(mm, axis=1) / base[rows])
    vals = np.array(vals)
    mu = np.nanmean(vals, 1)
    se = np.nanstd(vals, 1, ddof=1) / np.sqrt((~np.isnan(vals)).sum(1))
    x = np.arange(5)
    ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=TYPE_COL[tname], alpha=0.15, lw=0)
    ax.plot(
        x, mu, color=TYPE_COL[tname], lw=1.8, marker=TYPE_MK[tname], ms=5, label=f'{tname} (n={rows.sum()})'
    )
ax.axhline(100, color=MID, lw=0.8, ls='--')
ax.axvspan(-0.3, 1.5, color='#f0f0f0', lw=0)
ax.set_xticks(range(5))
ax.set_xticklabels(list(wk))
ax.set_ylabel('Use, % of preintervention mean')
ax.set_title('B  By observed response type')
ax.legend(fontsize=7.3, loc='lower left')
ax.set_ylim(58, 118)
fig.tight_layout()
save(fig, 'Figure5_observed')

# Figure 5: predictive performance with CI ----------------
ci = pd.read_csv(f'{BOOT}/bootstrap_ci_metrics.csv')
c = ci[(ci.analysis == 'main')]
bbs = [('lstm', 'LSTM'), ('gru', 'GRU'), ('transformer', 'Transformer'), ('tcn', 'TCN')]
heads = [
    ('plain', 'Standard forecast', LIGHT, 'o'),
    ('direct', 'Baseline-informed forecast', MID, 'D'),
    ('dyncons', 'Response curve model (proposed)', BLUE, 's'),
]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[1.6, 1]))
for k, (metric, ax, lab) in enumerate([('MSE', axs[0], 'MSE, min² (95% CI)'), ('R2', axs[1], 'R² (95% CI)')]):
    for j, (bb, bn) in enumerate(bbs):
        for h, (hd, hn, col, mk) in enumerate(heads):
            r = c[(c.model == f'{bb}|{hd}') & (c.metric == metric)].iloc[0]
            x = j + (h - 1) * 0.24
            ax.errorbar(
                x,
                r.estimate / (1000 if metric == 'MSE' else 1),
                yerr=[
                    [(r.estimate - r.lo) / (1000 if metric == 'MSE' else 1)],
                    [(r.hi - r.estimate) / (1000 if metric == 'MSE' else 1)],
                ],
                fmt=mk,
                color=col,
                ms=5.5,
                lw=1.3,
                capsize=0,
                label=hn if j == 0 else None,
                mec='white',
                mew=0.6,
            )
    for ref, ls, nm in [
        ('last3_mean', '--', 'Last-3-day mean'),
        ('baseline_mean', ':', 'Preintervention mean'),
    ]:
        r = c[(c.model == f'reference|{ref}') & (c.metric == metric)].iloc[0]
        v = r.estimate / (1000 if metric == 'MSE' else 1)
        ax.axhline(v, color=ORANGE if ref == 'last3_mean' else '#6a4ce2', ls=ls, lw=1.1, label=nm)
    ax.set_xticks(range(4))
    ax.set_xticklabels([b[1] for b in bbs])
    ax.set_ylabel(lab.replace('min²', '×1000 min²') if metric == 'MSE' else lab)
axs[0].set_title('A  Mean squared error (lower is better)')
axs[1].set_title('B  R² (higher is better)')
h, l = axs[0].get_legend_handles_labels()
o5 = [2, 3, 4, 0, 1]
fig.legend(
    [h[i] for i in o5],
    [l[i] for i in o5],
    loc='lower center',
    ncol=3,
    fontsize=7.6,
    bbox_to_anchor=(0.5, -0.1),
)
fig.tight_layout()
save(fig, 'Figure6_performance')

# Figure 6: sensitivity ----------------
red = pd.read_csv(f'{BOOT}/bootstrap_ci_reduction.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
refs = [
    ('direct', 'vs baseline-informed forecast', BLUE, 's'),
    ('last3_mean', 'vs last-3-day mean', ORANGE, 'o'),
    ('baseline_mean', 'vs preintervention mean', '#6a4ce2', '^'),
]
for ax, (pref, xs, xl, ttl) in zip(
    axs,
    [
        ('inputlen_', [3, 5, 7, 14], 'Input length, days', 'A  Input length (horizon 3 days)'),
        (
            'horizon_',
            [1, 3, 5, 7],
            'Forecast horizon, days',
            'B  Forecast horizon (input 7 days; common origins)',
        ),
    ],
):
    for i, (ref, nm, col, mk) in enumerate(refs):
        e, lo, hi = [], [], []
        for x in xs:
            an = f'{pref}{x}' + ('_common' if pref == 'horizon_' else '')
            r = red[(red.analysis == an) & (red.reference == ref)].iloc[0]
            e.append(r.reduction_pct)
            lo.append(r.reduction_pct - r.lo)
            hi.append(r.hi - r.reduction_pct)
        xx = np.arange(len(xs)) + (i - 1) * 0.16
        ax.errorbar(xx, e, yerr=[lo, hi], fmt=mk, color=col, ms=5, lw=1.2, label=nm, mec='white', mew=0.6)
    ax.axhline(0, color=MID, lw=0.8)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    ax.set_xlabel(xl)
    ax.set_title(ttl, fontsize=9.5)
axs[0].set_ylabel('MSE reduction by the proposed\nmodel, % (95% CI)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=7.6, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
save(fig, 'Figure7_sensitivity')

# Figure 7: s and k (out-of-sample) ----------------
sk = pd.read_csv(f'{CV}/types/person_sk_79.csv', encoding='utf-8-sig')
sk['type_en'] = sk['type'].map(TYPE_EN)
val = pd.read_csv(f'{CV}/types/param_validity_by_cutoff.csv', encoding='utf-8-sig')
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
rng = np.random.default_rng(1)
order = ['Nonresponder', 'Fading responder', 'Sustained responder']
for ax, col, ttl, lab, logy in [
    (axs[0], 's_t6', 'A  Initial reduction s (day 6)', 's', False),
    (axs[1], 'half_life_last', 'B  Half-life ln2/k (last origin)', 'Half-life, days (log scale)', True),
]:
    for i, t in enumerate(order):
        v = sk.loc[sk.type_en == t, col].dropna()
        x = i + rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x, v, s=14, color=TYPE_COL[t], marker=TYPE_MK[t], alpha=0.8, lw=0)
        ax.plot([i - 0.28, i + 0.28], [v.median()] * 2, color=DARK, lw=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Non-\nresponder', 'Fading\nresponder', 'Sustained\nresponder'], fontsize=8)
    ax.set_ylabel(lab)
    ax.set_title(ttl, fontsize=9.3)
    if logy:
        ax.set_yscale('log')
ax = axs[2]
v = val[val.cutoff_t >= 0]
ax.plot(
    v.cutoff_t, v.rho_s_early, color=BLUE, marker='o', ms=3.5, lw=1.6, label='s vs observed early reduction'
)
ax.plot(
    v.cutoff_t,
    -v.rho_k_late,
    color=ORANGE,
    marker='s',
    ms=3.5,
    lw=1.6,
    label='k vs observed rebound (sign flipped)',
)
ax.axhline(0, color=MID, lw=0.8)
ax.set_xlabel('Forecast origin (intervention day)')
ax.set_ylabel('Spearman ρ')
ax.set_title('C  Agreement with observed data', fontsize=9.3)
ax.legend(fontsize=6.8, loc='lower left')
ax.set_ylim(-0.22, 0.85)
fig.tight_layout()
save(fig, 'Figure8_parameters')

# Figure S1: data distribution and daily pattern ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.6))
pre = yv[td < 0]
post = yv[td >= 0]
axs[0].hist(pre[~np.isnan(pre)], bins=30, color=BLUE, alpha=0.6, label='Preintervention', density=True)
axs[0].hist(post[~np.isnan(post)], bins=30, color=ORANGE, alpha=0.5, label='Intervention', density=True)
axs[0].set_xlabel('Daily use, min')
axs[0].set_ylabel('Density')
axs[0].legend(fontsize=7)
axs[0].set_title('A  Daily use distribution', fontsize=9.3)
o = np.argsort(base)
axs[1].scatter(np.arange(79), base[o], s=8, color=BLUE)
axs[1].set_xlabel('Participants (sorted)')
axs[1].set_ylabel('Preintervention mean b, min/day')
axs[1].set_title('B  Individual baseline b', fontsize=9.3)
Hv = np.where(Xm, Xh, np.nan)
for msk, col, nm in [(td < 0, BLUE, 'Preintervention'), (td >= 0, ORANGE, 'Intervention')]:
    hh = np.nanmean(Hv[msk], axis=0)
    axs[2].plot(range(24), hh, color=col, lw=1.6, marker='o', ms=2.5, label=nm)
axs[2].set_xticks([0, 6, 12, 18, 23])
axs[2].set_xlabel('Hour of day')
axs[2].set_ylabel('Use, min/hour')
axs[2].legend(fontsize=7)
axs[2].set_title('C  Diurnal pattern', fontsize=9.3)
fig.tight_layout()
save(fig, 'FigureS1_data')

# Figure S2: individual trajectories ----------------
L = pd.read_csv(f'{CV}/eval/predictions_long.csv')
g = (
    L[(L.backbone == 'gru') & L['head'].isin(['dyncons', 'direct'])]
    .groupby(['participant', 'head', 'target_t'])
    .pred.mean()
    .unstack('head')
    .reset_index()
)
ref = (
    L[(L.backbone == 'reference') & (L.seed == 0)]
    .pivot_table(index=['participant', 'target_t'], columns='head', values='pred')
    .reset_index()
)
g = g.merge(ref, on=['participant', 'target_t'])
pick = []
for t in order:
    ids = per.index[per.type_en == t]
    # Choose two participants per type with median-ish baseline and complete data.
    cand = [p for p in ids if (g.participant == p).sum() >= 17]
    cand = sorted(cand, key=lambda p: abs(per.loc[p, 'baseline_min'] - per.baseline_min.median()))[:2]
    pick += [(p, t) for p in cand]
fig, axs = plt.subplots(2, 3, figsize=(7.6, 4.4), sharex=True)
for k, (p, t) in enumerate(pick):
    ax = axs[k % 2, k // 2]
    r = np.where(pid == p)[0][0]
    tdays = td[r]
    obs = yv[r]
    ax.plot(tdays, obs, color=LIGHT, lw=1, marker='o', ms=2.5, label='Observed')
    q = g[g.participant == p].sort_values('target_t')
    ax.plot(q.target_t, q.dyncons, color=BLUE, lw=1.8, label='Response curve model')
    ax.plot(q.target_t, q.direct, color=MID, lw=1.1, ls='-.', label='Baseline-informed forecast')
    ax.plot(q.target_t, q.last3_mean, color=ORANGE, lw=1.1, ls='--', label='Last-3-day mean')
    ax.axhline(per.loc[p, 'baseline_min'], color='#6a4ce2', lw=0.9, ls=':', label='Preintervention mean b')
    ax.axvline(-0.5, color=LIGHT, lw=0.8)
    ax.set_title(f'{t} ({p})', fontsize=8.5)
    ax.tick_params(labelsize=7.5)
for ax in axs[1]:
    ax.set_xlabel('Day relative to intervention start', fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel('Daily use, min', fontsize=8)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout()
save(fig, 'FigureS3_individuals')
