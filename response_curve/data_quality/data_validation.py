"""Check data reliability and summarize the processed variables.

Usage: python data_validation.py WORKBOOK RAW_AUDIT_PKL QC_CSV OUT
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings('ignore')
XLSX, RAW, QCF, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'tables').mkdir(exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
for f in font_manager.findSystemFonts():
    if 'NanumGothic.ttf' in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False
EXCL = ['p161']
rng = np.random.default_rng(2026)
R = {}  # results.json


def save(df, name):
    df.to_csv(OUT / 'tables' / f'{name}.csv', index=False, encoding='utf-8-sig')


# Read data.
h = pd.read_excel(XLSX, sheet_name='Input_1h')
raw = pickle.load(open(RAW, 'rb'))
qc = pd.read_csv(QCF)
# Day-level table (aggregated from the preprocessed output).
g = h.groupby(['participant', 'date'])
d = g.agg(
    study_day=('study_day', 'first'),
    t=('t_intervention_day', 'first'),
    is_weekend=('is_weekend', 'first'),
    usage=('usage_min', 'sum'),
    sessions=('n_sessions', 'sum'),
    short=('n_short_checks', 'sum'),
    hedonic=('hedonic_min', 'sum'),
    collected=('collected_share', 'mean'),
    day_ok=('day_ok', 'first'),
).reset_index()
d['period'] = np.select(
    [d.t < 0, d.t < 7, d.t < 14],
    ['Preintervention', 'Intervention week 1', 'Intervention week 2'],
    'Intervention week 3',
)
# Daily values recomputed from the raw logs (reproducibility, screen-on time during collection gaps, sessions > 2 h).
rd = pd.concat([r['daily'] for r in raw])
rd['date'] = rd['day'].dt.strftime('%Y-%m-%d')
d = d.merge(
    rd[['participant', 'date', 'screen_min', 'screen_min_uncollected', 'screen_min_long2h']],
    on=['participant', 'date'],
    how='left',
)
d['hedonic_share'] = np.where(d.usage > 0, d.hedonic / d.usage, np.nan)
A = d[~d.participant.isin(EXCL)].copy()  # Analysis sample (79 participants).
V = A[A.day_ok == 1].copy()  # Valid days
N_ALL, N = d.participant.nunique(), A.participant.nunique()
R['n_all'], R['n'] = int(N_ALL), int(N)
R['dates'] = [d.date.min(), d.date.max()]
R['iv_start_range'] = [qc.intervention_start.min(), qc.intervention_start.max()]
R['n_iv_start_dates'] = int(qc[~qc.participant.isin(EXCL)].intervention_start.nunique())

# 1. Descriptive statistics of raw variables (for the codebook).
rows = []
tot_rows = sum(r['n_rows'] for r in raw)
from collections import Counter

for c in raw[0]['columns']:
    if c in ('device_id', 'timestamp', 'timestamp_ms'):
        rows.append(
            {
                'Variable': c,
                'Recorded rows (%)': 100.0,
                'Participants with records': len(raw),
                'Observed range': '',
                'Out-of-range values': 0,
            }
        )
        continue
    nn = sum(r['num'].get(c, r['cat'].get(c, {})).get('nonnull', 0) for r in raw)
    has_people = sum(1 for r in raw if r['num'].get(c, r['cat'].get(c, {})).get('nonnull', 0) > 0)
    xs = [r['num'][c] for r in raw if c in r['num'] and r['num'][c]['nonnull'] > 0]
    cs = [r['cat'][c] for r in raw if c in r['cat'] and r['cat'][c]['nonnull'] > 0]
    rng_txt, oor = 'no records', 0
    if cs:
        cnt = Counter()
        nu = 0
        for x in cs:
            cnt.update(x['vc'])
            nu = max(nu, x['n_unique'])
        rng_txt = (
            f'app names (up to {nu} per participant)'
            if c == 'top_app'
            else 'connected Bluetooth device names (contain user names; must be de-identified before any data release)'
            if c == 'audio_connectedBluetoothDevices'
            else ', '.join(f'{k}({v / sum(cnt.values()) * 100:.1f}%)' for k, v in cnt.most_common(7))
        )
    elif xs:
        rng_txt = f'{np.median([x["p01"] for x in xs]):.4g} ~ {np.median([x["p99"] for x in xs]):.4g} (min {min(x["min"] for x in xs):.4g}, max {max(x["max"] for x in xs):.4g})'
        oor = sum(x.get('out_of_range', 0) for x in xs)
    rows.append(
        {
            'Variable': c,
            'Recorded rows (%)': round(100 * nn / tot_rows, 2),
            'Participants with records': has_people,
            'Observed range': rng_txt,
            'Out-of-range values': oor,
        }
    )
raw_tab = pd.DataFrame(rows)
save(raw_tab, 'A1_raw_variable_descriptives')
R['raw_total_rows'] = int(tot_rows)
R['raw_rows_per_person'] = [
    int(np.median([r['n_rows'] for r in raw])),
    int(min(r['n_rows'] for r in raw)),
    int(max(r['n_rows'] for r in raw)),
]
mag = sum(r['num']['acc_magnitude']['out_of_range'] for r in raw)
R['acc_gt8g'] = int(mag)


# 2. Descriptive summary.
def desc(x):
    x = pd.Series(x).dropna()
    return {
        'n': int(len(x)),
        'mean': x.mean(),
        'sd': x.std(),
        'median': x.median(),
        'q1': x.quantile(0.25),
        'q3': x.quantile(0.75),
        'min': x.min(),
        'max': x.max(),
    }


# 2-1. Participant level (Table 1).
P = V.groupby('participant')
base = V[V.t < 0].groupby('participant')
ivp = V[V.t >= 0].groupby('participant')
per = pd.DataFrame(
    {
        'valid_days': A.groupby('participant').day_ok.sum(),
        'valid_base_days': A[A.t < 0].groupby('participant').day_ok.sum(),
        'b': base.usage.mean(),
        'b_sd': base.usage.std(),
        'b_weekday': V[(V.t < 0) & (V.is_weekend == 0)].groupby('participant').usage.mean(),
        'b_weekend': V[(V.t < 0) & (V.is_weekend == 1)].groupby('participant').usage.mean(),
        'b_sessions': base.sessions.mean(),
        'b_short': base.short.mean(),
        'b_short_ratio': base.short.sum() / base.sessions.sum(),
        'b_hedonic': base.hedonic.mean(),
        'b_hedonic_share': base.hedonic.sum() / base.usage.sum(),
        'iv_usage': ivp.usage.mean(),
        'iv_w1': V[V.period == 'Intervention week 1'].groupby('participant').usage.mean(),
        'iv_w3': V[V.period == 'Intervention week 3'].groupby('participant').usage.mean(),
    }
).reset_index()
per['b_cv'] = per.b_sd / per.b
per['change'] = per.iv_usage - per.b
per['change_pct'] = 100 * per.change / per.b
save(per.round(4), 'B1_per_participant_summary')
T1 = {
    k: desc(per[k])
    for k in [
        'valid_days',
        'valid_base_days',
        'b',
        'b_sd',
        'b_cv',
        'b_weekday',
        'b_weekend',
        'b_sessions',
        'b_short',
        'b_short_ratio',
        'b_hedonic',
        'b_hedonic_share',
        'iv_usage',
        'iv_w1',
        'iv_w3',
        'change',
        'change_pct',
    ]
}
R['T1'] = T1
R['weekend_diff'] = {
    'mean': float((per.b_weekend - per.b_weekday).mean()),
    'p': float(stats.wilcoxon(per.b_weekend, per.b_weekday).pvalue),
}
R['n_full_days'] = int((per.valid_days == 35).sum())
R['n_reduced'] = int((per.change < 0).sum())

# 2-2. Daily variables by period.
rows = []
VAR = [
    ('usage', 'Daily use (min)'),
    ('sessions', 'Daily sessions (n)'),
    ('short', 'Daily short checks (n)'),
    ('hedonic', 'Daily hedonic app time (min)'),
    ('hedonic_share', 'Hedonic app share'),
]
for v, lab in VAR:
    for per_name in [
        'All',
        'Preintervention',
        'Intervention week 1',
        'Intervention week 2',
        'Intervention week 3',
    ]:
        sub = V if per_name == 'All' else V[V.period == per_name]
        full = A if per_name == 'All' else A[A.period == per_name]
        s = desc(sub[v])
        s.update({'Variable': lab, 'Period': per_name, 'Missing (%)': 100 * (1 - full.day_ok.mean())})
        rows.append(s)
T2 = pd.DataFrame(rows)[
    ['Variable', 'Period', 'n', 'mean', 'sd', 'median', 'q1', 'q3', 'min', 'max', 'Missing (%)']
]
save(T2.round(3), 'B2_daily_variables_by_period')
R['T2'] = T2.round(4).to_dict('records')

# 2-3. Hourly-bin variables.
H = h[(~h.participant.isin(EXCL)) & (h.day_ok == 1)]
rows = []
for v, lab in [
    ('usage_min', 'usage_min (min/hour)'),
    ('n_sessions', 'n_sessions (n/hour)'),
    ('n_short_checks', 'n_short_checks (n/hour)'),
    ('hedonic_min', 'hedonic_min (min/hour)'),
    ('collected_share', 'collected_share'),
]:
    s = desc(H[v])
    s['Variable'] = lab
    s['Zero share (%)'] = 100 * (H[v] == 0).mean()
    rows.append(s)
T3 = pd.DataFrame(rows)[['Variable', 'n', 'mean', 'sd', 'median', 'q1', 'q3', 'min', 'max', 'Zero share (%)']]
save(T3.round(3), 'B3_hourly_variables')
R['T3'] = T3.round(4).to_dict('records')
cat = H[H.usage_min > 0].groupby('top_app_category').usage_min.size()
R['top_cat'] = (100 * cat / cat.sum()).sort_values(ascending=False).round(1).to_dict()

# Figure 1: distribution, per participant, time of day, days since intervention.
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
ax[0, 0].hist(V[V.t < 0].usage, bins=40, color='#4C78A8', alpha=0.75, label='Preintervention')
ax[0, 0].hist(V[V.t >= 0].usage, bins=40, color='#F58518', alpha=0.55, label='Intervention')
ax[0, 0].set(title='(a) Distribution of daily use', xlabel='min/day', ylabel='person-days')
ax[0, 0].legend()
order = per.sort_values('b').participant
bx = [V[(V.participant == p) & (V.t < 0)].usage.values for p in order]
ax[0, 1].boxplot(bx, showfliers=False, widths=0.6, medianprops=dict(color='#4C78A8'))
ax[0, 1].set(
    title='(b) Preintervention daily use per participant (sorted by mean)',
    xlabel='Participants (n=79)',
    ylabel='min/day',
    xticks=[],
)
hp = (
    H.assign(period=np.where(H.t_intervention_day < 0, 'Preintervention', 'Intervention'))
    .groupby(['period', 'step_in_day'])
    .usage_min.mean()
    .unstack(0)
)
ax[1, 0].plot(hp.index - 1, hp['Preintervention'], '-o', ms=3, color='#4C78A8', label='Preintervention')
ax[1, 0].plot(hp.index - 1, hp['Intervention'], '-o', ms=3, color='#F58518', label='Intervention')
ax[1, 0].set(title='(c) Mean use by hour of day', xlabel='Hour', ylabel='min/hour', xticks=range(0, 24, 3))
ax[1, 0].legend()
dm = V.groupby('t').usage.agg(['mean', 'sem'])
ax[1, 1].plot(dm.index, dm['mean'], '-o', ms=3, color='#333333')
ax[1, 1].fill_between(
    dm.index, dm['mean'] - 1.96 * dm['sem'], dm['mean'] + 1.96 * dm['sem'], color='#999999', alpha=0.3
)
ax[1, 1].axvline(-0.5, color='#E45756', ls='--')
ax[1, 1].text(0, ax[1, 1].get_ylim()[1] * 0.97, ' Intervention start', color='#E45756', va='top')
ax[1, 1].set(
    title='(d) Mean daily use by intervention day (95% CI)',
    xlabel='Days since intervention start',
    ylabel='min/day',
)
plt.tight_layout()
plt.savefig(OUT / 'figures' / 'fig1_distribution_and_patterns.png', dpi=170)
plt.close()


# 3. Reliability checks.
# 3-1. Completeness
def longest_run(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


comp = (
    d.sort_values(['participant', 'study_day'])
    .groupby('participant')
    .agg(
        missing_days=('day_ok', lambda x: int((x == 0).sum())),
        longest_missing_run=('day_ok', longest_run),
        base_missing=('day_ok', lambda x: 0),
        mean_collected=('collected', 'mean'),
    )
    .reset_index()
)
comp['base_missing'] = d[d.t < 0].groupby('participant').day_ok.apply(lambda x: int((x == 0).sum())).values
comp['iv_missing'] = comp.missing_days - comp.base_missing
comp['missing_pct'] = 100 * comp.missing_days / 35
comp = comp.merge(
    pd.DataFrame(
        [
            {
                'participant': r['participant'],
                'gap_hours': r['gaps_gt3min_hours'],
                'max_gap_h': r['max_gap_hours'],
            }
            for r in raw
        ]
    ),
    on='participant',
)
save(comp.round(3), 'C1_completeness_per_participant')
R['miss_dist'] = comp[~comp.participant.isin(EXCL)].missing_days.value_counts().sort_index().to_dict()
R['miss_total_pct'] = float(100 * (1 - A.day_ok.mean()))
R['miss_by_period'] = {k: float(100 * (1 - v)) for k, v in A.groupby('period').day_ok.mean().items()}
R['miss_gt20'] = comp[(comp.missing_pct > 20) & ~comp.participant.isin(EXCL)].participant.tolist()
R['miss_gt20_n'] = len(R['miss_gt20'])
R['longest_run_max'] = int(comp[~comp.participant.isin(EXCL)].longest_missing_run.max())
R['min_valid_base_days'] = int(per.valid_base_days.min())
R['n_base_lt10'] = int((per.valid_base_days < 10).sum())
R['p161'] = comp[comp.participant == 'p161'].iloc[0].to_dict()
R['zero_days'] = int((V.usage == 0).sum())
R['lt10_days'] = int((V.usage < 10).sum())
R['collected_hourly'] = {
    'mean': float(H.collected_share.mean()),
    'share_full': float(100 * (H.collected_share == 1).mean()),
}

# 3-2. Plausibility of values.
R['impossible'] = {
    'hour_gt60': int((h.usage_min > 60.0001).sum()),
    'hedonic_gt_usage': int((h.hedonic_min > h.usage_min + 1e-6).sum()),
    'short_gt_sessions': int((h.n_short_checks > h.n_sessions).sum()),
    'day_gt1440': int((d.usage > 1440.01).sum()),
    'negative': int((h[['usage_min', 'n_sessions', 'n_short_checks', 'hedonic_min']] < 0).sum().sum()),
    'hedonic_gt_usage_maxdiff': float((h.hedonic_min - h.usage_min).max()),
    'day_ge20h': int((V.usage >= 1200).sum()),
    'day_ge23h': int((V.usage >= 1380).sum()),
    'day_ge20h_people': int(V[V.usage >= 1200].participant.nunique()),
    'day_zero_sessions': int((V.sessions == 0).sum()),
    'day_zero_sessions_usage_med': float(V[V.sessions == 0].usage.median())
    if (V.sessions == 0).any()
    else 0.0,
}
q1, q3 = V.usage.quantile([0.25, 0.75])
iqr = q3 - q1
R['iqr_fence'] = {
    'q1': q1,
    'q3': q3,
    'upper3': q3 + 3 * iqr,
    'n_gt_upper3': int((V.usage > q3 + 3 * iqr).sum()),
    'upper15': q3 + 1.5 * iqr,
    'n_gt_upper15': int((V.usage > q3 + 1.5 * iqr).sum()),
}
med = V.groupby('participant').usage.transform('median')
mad = V.groupby('participant').usage.transform(lambda x: stats.median_abs_deviation(x, scale='normal'))
V['robust_z'] = (V.usage - med) / mad.replace(0, np.nan)
R['mad_out'] = {
    'n': int((V.robust_z.abs() > 3.5).sum()),
    'pct': float(100 * (V.robust_z.abs() > 3.5).mean()),
    'people': int(V[V.robust_z.abs() > 3.5].participant.nunique()),
    'n_high': int((V.robust_z > 3.5).sum()),
}
save(
    V[V.robust_z.abs() > 3.5][
        ['participant', 'date', 't', 'usage', 'robust_z', 'screen_min_long2h', 'screen_min_uncollected']
    ].round(2),
    'C2_extreme_days_MAD',
)
# 'Screen-on' time during collection gaps and sessions longer than 2 h (from raw logs).
R['uncollected'] = {
    'share_pct': float(100 * V.screen_min_uncollected.sum() / V.usage.sum()),
    'days_gt30': int((V.screen_min_uncollected > 30).sum()),
    'days_gt60': int((V.screen_min_uncollected > 60).sum()),
    'invalid_share_pct': float(
        100 * A[A.day_ok == 0].screen_min_uncollected.sum() / max(A[A.day_ok == 0].usage.sum(), 1)
    ),
}
R['long2h'] = {
    'share_pct': float(100 * V.screen_min_long2h.sum() / V.usage.sum()),
    'days_any': int((V.screen_min_long2h > 0).sum()),
    'days_pct': float(100 * (V.screen_min_long2h > 0).mean()),
    'people_any': int(V[V.screen_min_long2h > 0].participant.nunique()),
}
sess = pd.DataFrame(
    [
        {
            k: r[k]
            for k in [
                'participant',
                'n_sessions',
                'sess_gt2h',
                'sess_gt4h',
                'sess_max_h',
                'sess_median_sec',
                'sess_min_in_gaps',
            ]
        }
        for r in raw
    ]
)
save(sess.round(3), 'C3_session_length')
LS = pd.read_csv(Path(RAW).parent / 'long_sessions.csv')
LS = LS[~LS.participant.isin(EXCL)]
LS['sw_per_h'] = LS.n_app_switch / (LS.dur_min / 60)
R['long_detail'] = {
    'n': int(len(LS)),
    'dur_med': float(LS.dur_min.median()),
    'sw_per_h_med': float(LS.sw_per_h.median()),
    'no_app': int((LS.n_app_events == 0).sum()),
    'idle_tail_share': float(100 * LS.min_after_last_app.sum() / LS.dur_min.sum()),
    'idle_tail_med': float(LS.min_after_last_app.median()),
    'charging_pct': float(100 * LS.charging.mean()),
    'night_pct': float(100 * LS.start_hour.between(0, 5).mean()),
    'reon_long': int(sum(r['sess_gt2h_with_reon'] for r in raw)),
    'reon_all': int(sum(r['sess_gt2h_with_reon'] + r['sess_le2h_with_reon'] for r in raw)),
    'n_sess_all': int(sum(r['n_sessions'] for r in raw)),
}
R['long_detail']['idle_of_total_pct'] = R['long_detail']['idle_tail_share'] * R['long2h']['share_pct'] / 100
R['sess'] = {
    'median_sec': float(sess.sess_median_sec.median()),
    'gt4h_people': int((sess.sess_gt4h > 0).sum()),
    'max_h': float(sess.sess_max_h.max()),
    'max_h_who': sess.loc[sess.sess_max_h.idxmax(), 'participant'],
}
# Sensitivity: recompute the preintervention mean b (i) without screen-on time during collection gaps, (ii) without sessions > 2 h.
bs = (
    V[V.t < 0]
    .groupby('participant')
    .agg(
        b=('usage', 'mean'),
        b_nogap=('usage', lambda x: (x - V.loc[x.index, 'screen_min_uncollected']).mean()),
        b_nolong=('usage', lambda x: (x - V.loc[x.index, 'screen_min_long2h']).mean()),
    )
)
R['sens_b'] = {
    'r_nogap': float(stats.spearmanr(bs.b, bs.b_nogap)[0]),
    'r_nolong': float(stats.spearmanr(bs.b, bs.b_nolong)[0]),
    'diff_nogap': float((bs.b - bs.b_nogap).median()),
    'diff_nolong': float((bs.b - bs.b_nolong).median()),
    'diff_nogap_max': float((bs.b - bs.b_nogap).max()),
}
# Does the intervention effect (first-week change) hold without sessions > 2 h?
ch = (
    V.assign(u2=V.usage - V.screen_min_long2h)
    .groupby(['participant', 'period'])[['usage', 'u2']]
    .mean()
    .unstack()
)
R['sens_effect'] = {
    'orig': float((ch['usage']['Intervention week 1'] - ch['usage']['Preintervention']).mean()),
    'nolong': float((ch['u2']['Intervention week 1'] - ch['u2']['Preintervention']).mean()),
    'p_nolong': float(
        stats.wilcoxon(ch['u2']['Intervention week 1'], ch['u2']['Preintervention'], nan_policy='omit').pvalue
    ),
}

# 3-3. Timestamp and record consistency.
ts = pd.DataFrame(
    [
        {
            k: r[k]
            for k in [
                'participant',
                'n_rows',
                'n_device_id',
                'device_matches_filename',
                'ts_ms_missing',
                'dup_rows',
                'dup_ts_ms',
                'ts_backward_n',
                'ts_backward_max_sec',
                'ts_str_vs_ms_gt1s',
                'ts_str_vs_ms_median_diff_h',
                'span_days',
                'median_interval_sec',
                'gaps_gt3min_n',
                'gaps_gt3min_hours',
                'gaps_gt1h_n',
                'max_gap_hours',
            ]
        }
        for r in raw
    ]
)
ts = ts.merge(qc[['participant', 'screen_on_dup_ignored', 'screen_off_orphan_ignored']], on='participant')
save(ts.round(3), 'C4_timestamp_consistency')
R['ts'] = {
    'dev_ok': int(ts.device_matches_filename.sum()),
    'dup_rows_pct': float(100 * ts.dup_rows.sum() / ts.n_rows.sum()),
    'dup_people': int((ts.dup_rows > 0).sum()),
    'back_people': int((ts.ts_backward_n > 0).sum()),
    'back_pct': float(100 * ts.ts_backward_n.sum() / ts.n_rows.sum()),
    'back_max_h': float(ts.ts_backward_max_sec.max() / 3600),
    'ms_missing_who': ts[ts.ts_ms_missing > 0].participant.tolist(),
    'ms_missing_n': int(ts.ts_ms_missing.sum()),
    'str_ms_who': ts[ts.ts_str_vs_ms_gt1s > 0][
        ['participant', 'ts_str_vs_ms_gt1s', 'ts_str_vs_ms_median_diff_h']
    ]
    .round(2)
    .values.tolist(),
    'span': [float(ts.span_days.min()), float(ts.span_days.max())],
    'interval_med': float(ts.median_interval_sec.median()),
    'gap1h_med': float(ts.gaps_gt1h_n.median()),
    'gap_h_med': float(ts.gaps_gt3min_hours.median()),
    'on_dup': float(ts.screen_on_dup_ignored.median()),
    'off_orphan': float(ts.screen_off_orphan_ignored.median()),
    'on_dup_pct': float(
        100
        * ts.screen_on_dup_ignored.sum()
        / sum(r['cat']['screen_state']['vc'].get('android.intent.action.SCREEN_ON', 0) for r in raw)
    ),
}
# Does daily use recomputed from raw logs equal the preprocessed value?
both = d[(d.day_ok == 1) & d.screen_min.notna()]
R['repro_maxdiff'] = float((both.usage - both.screen_min).abs().max())
R['repro_n'] = int(len(both))

# 3-4. Intervention delivery records (intervention_yn).
iv = []
for r in raw:
    b_ = sum(v for k, v in r['iv_by_tday'].items() if k < 0)
    a_ = {k: v for k, v in r['iv_by_tday'].items() if 0 <= k <= 20}
    iv.append(
        {
            'participant': r['participant'],
            'before': b_,
            'days_with_prompt': len(a_),
            'per_day_median': float(np.median(list(a_.values()))) if a_ else 0,
            'total': sum(a_.values()),
        }
    )
iv = pd.DataFrame(iv)
save(iv, 'C5_intervention_prompt_records')
R['iv'] = {
    'before_total': int(iv.before.sum()),
    'all21': int((iv.days_with_prompt == 21).sum()),
    'less': iv[iv.days_with_prompt < 21][['participant', 'days_with_prompt']].values.tolist(),
    'per_day': float(iv.per_day_median.median()),
    'total_med': float(iv.total.median()),
}


# 3-5. Stability (reliability): preintervention week 1 vs week 2, odd vs even days.
def icc_all(Y):
    Y = np.asarray(Y, float)
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(0) - gm) ** 2).sum()
    sst = ((Y - gm) ** 2).sum()
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    msw = (ssc + sse) / (n * (k - 1))
    return {
        'ICC(1,1)': (msr - msw) / (msr + (k - 1) * msw),
        'ICC(2,1)': (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n),
        'ICC(3,1)': (msr - mse) / (msr + (k - 1) * mse),
        'ICC(2,k)': (msr - mse) / (msr + (msc - mse) / n),
    }


def boot_icc(Y, key, B=2000):
    Y = np.asarray(Y)
    n = len(Y)
    out = [icc_all(Y[rng.integers(0, n, n)])[key] for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


BV = V[V.t < 0].copy()
BV['week'] = np.where(BV.t < -7, 1, 2)
BV['half'] = np.where(BV.study_day % 2 == 1, 'odd', 'even')
rel_rows = []
for v, lab in VAR[:4] + [('hedonic_share', 'Hedonic app share')]:
    if v == 'hedonic_share':
        wk = (
            BV.groupby(['participant', 'week'])
            .apply(lambda x: x.hedonic.sum() / x.usage.sum())
            .unstack()
            .dropna()
        )
        oe = (
            BV.groupby(['participant', 'half'])
            .apply(lambda x: x.hedonic.sum() / x.usage.sum())
            .unstack()
            .dropna()
        )
    else:
        wk = BV.groupby(['participant', 'week'])[v].mean().unstack().dropna()
        oe = BV.groupby(['participant', 'half'])[v].mean().unstack().dropna()
    ic = icc_all(wk.values)
    c21 = boot_icc(wk.values, 'ICC(2,1)')
    c31 = boot_icc(wk.values, 'ICC(3,1)')
    r_oe = stats.pearsonr(oe['odd'], oe['even'])[0]
    sb = 2 * r_oe / (1 + r_oe)
    oe_b = []
    for _ in range(2000):
        ii = rng.integers(0, len(oe), len(oe))
        rr = np.corrcoef(oe.values[ii, 0], oe.values[ii, 1])[0, 1]
        oe_b.append(2 * rr / (1 + rr))
    diff = wk[2] - wk[1]
    rel_rows.append(
        {
            'Variable': lab,
            'n': len(wk),
            'Week 1 mean': wk[1].mean(),
            'Week 2 mean': wk[2].mean(),
            'Difference (week 2 - week 1)': diff.mean(),
            'Difference P (paired t)': stats.ttest_rel(wk[2], wk[1]).pvalue,
            'LoA lower': diff.mean() - 1.96 * diff.std(),
            'LoA upper': diff.mean() + 1.96 * diff.std(),
            'ICC(2,1)': ic['ICC(2,1)'],
            'ICC(2,1) CI': f'{c21[0]:.2f}–{c21[1]:.2f}',
            'ICC(3,1)': ic['ICC(3,1)'],
            'ICC(3,1) CI': f'{c31[0]:.2f}–{c31[1]:.2f}',
            'ICC(2,k)': ic['ICC(2,k)'],
            'Odd-even r': r_oe,
            'Spearman-Brown': sb,
            'SB CI': f'{np.percentile(oe_b, 2.5):.2f}–{np.percentile(oe_b, 97.5):.2f}',
        }
    )
REL = pd.DataFrame(rel_rows)
save(REL.round(4), 'C6_test_retest_reliability')
R['REL'] = REL.round(4).to_dict('records')
# Day-level ICC(1) and reliability of k-day means (mixed model, adjusted for weekday).
m0 = smf.mixedlm('usage ~ is_weekend', BV, groups=BV['participant']).fit(reml=True)
tau2, sig2 = float(m0.cov_re.iloc[0, 0]), float(m0.scale)
icc_day = tau2 / (tau2 + sig2)
sbk = lambda k: k * icc_day / (1 + (k - 1) * icc_day)
k75 = int(np.ceil(0.75 * (1 - icc_day) / (icc_day * 0.25)))
k90 = int(np.ceil(0.9 * (1 - icc_day) / (icc_day * 0.1)))
R['icc_day'] = {
    'icc': icc_day,
    'tau': np.sqrt(tau2),
    'sigma': np.sqrt(sig2),
    'rel7': sbk(7),
    'rel14': sbk(14),
    'k75': k75,
    'k90': k90,
    'mean_valid_base': float(per.valid_base_days.mean()),
    'rel_min_days': sbk(R['min_valid_base_days']),
}
# Bland-Altman figure
wk = BV.groupby(['participant', 'week']).usage.mean().unstack().dropna()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].scatter(wk[1], wk[2], s=18, color='#4C78A8')
lim = [0, max(wk.max()) * 1.05]
ax[0].plot(lim, lim, '--', color='#888888')
ax[0].set(
    xlim=lim,
    ylim=lim,
    xlabel='Preintervention week 1 mean (min/day)',
    ylabel='Preintervention week 2 mean (min/day)',
    title=f'(a) Week 1 vs week 2 (ICC(2,1) = {REL.iloc[0]["ICC(2,1)"]:.2f})',
)
mm, df_ = (wk[1] + wk[2]) / 2, wk[2] - wk[1]
ax[1].scatter(mm, df_, s=18, color='#4C78A8')
for yv, ls in [
    (df_.mean(), '-'),
    (df_.mean() - 1.96 * df_.std(), '--'),
    (df_.mean() + 1.96 * df_.std(), '--'),
]:
    ax[1].axhline(yv, ls=ls, color='#E45756')
ax[1].set(
    xlabel='Mean of the two weeks (min/day)', ylabel='Week 2 - week 1 (min/day)', title='(b) Bland–Altman'
)
plt.tight_layout()
plt.savefig(OUT / 'figures' / 'fig2_test_retest_reliability.png', dpi=170)
plt.close()

# 3-6. Baseline (preintervention) stability: trend.
sl = []
for p, x in BV.groupby('participant'):
    X = sm.add_constant(x[['t', 'is_weekend']].astype(float))
    f = sm.OLS(x.usage, X).fit()
    sl.append({'participant': p, 'slope': f.params['t'], 'p': f.pvalues['t'], 'n': len(x)})
sl = pd.DataFrame(sl)
from statsmodels.stats.multitest import multipletests

sl['q_bh'] = multipletests(sl.p, method='fdr_bh')[1]
save(sl.round(4), 'C7_preintervention_slope_per_participant')
mtr = smf.mixedlm('usage ~ t + is_weekend', BV, groups=BV['participant'], re_formula='~t').fit(reml=True)
ci = mtr.conf_int().loc['t']
R['trend'] = {
    'slope': float(mtr.params['t']),
    'ci': [float(ci[0]), float(ci[1])],
    'p': float(mtr.pvalues['t']),
    'weekend': float(mtr.params['is_weekend']),
    'weekend_p': float(mtr.pvalues['is_weekend']),
    'n_p05': int((sl.p < 0.05).sum()),
    'n_q05': int((sl.q_bh < 0.05).sum()),
    'n_up': int(((sl.p < 0.05) & (sl.slope > 0)).sum()),
    'n_down': int(((sl.p < 0.05) & (sl.slope < 0)).sum()),
    'slope_med': float(sl.slope.median()),
    'rel_drift_pct': float(100 * mtr.params['t'] * 13 / per.b.mean()),
}
# Weekday effect: preintervention mean by weekday.
R['dow'] = BV.assign(dow=pd.to_datetime(BV.date).dt.dayofweek).groupby('dow').usage.mean().round(1).tolist()

# 3-7. Missingness mechanism: missing day ~ intervention period + weekend + study day + person's preintervention use (standardized), GEE (exchangeable, clustered by person).
M = A.merge(per[['participant', 'b']], on='participant')
M['miss'] = 1 - M.day_ok
M['b_z'] = (M.b - M.b.mean()) / M.b.std()
M['iv'] = (M.t >= 0).astype(int)
M['sd10'] = M.study_day / 10
gee = smf.gee(
    'miss ~ iv + is_weekend + sd10 + b_z',
    'participant',
    M,
    family=sm.families.Binomial(),
    cov_struct=sm.cov_struct.Exchangeable(),
).fit()
ci = gee.conf_int()
R['gee'] = {
    k: {
        'OR': float(np.exp(gee.params[k])),
        'lo': float(np.exp(ci.loc[k, 0])),
        'hi': float(np.exp(ci.loc[k, 1])),
        'p': float(gee.pvalues[k]),
    }
    for k in ['iv', 'is_weekend', 'sd10', 'b_z']
}
# Is use on the day before a missing day different from usual (do missing days follow heavy/light days?).
M = M.sort_values(['participant', 'study_day'])
M['next_miss'] = M.groupby('participant').miss.shift(-1)
pv_ = M[(M.day_ok == 1) & M.next_miss.notna()].copy()
pv_['dev'] = pv_.usage - pv_.groupby('participant').usage.transform('mean')
a_, b_ = pv_[pv_.next_miss == 1].dev, pv_[pv_.next_miss == 0].dev
R['prev_day'] = {
    'n_miss': int(len(a_)),
    'dev_before_miss': float(a_.mean()),
    'p': float(stats.mannwhitneyu(a_, b_).pvalue),
}
# Preintervention mean and change: participants with vs without missing days.
has = per.merge(comp[['participant', 'missing_days']], on='participant')
has['any'] = has.missing_days > 0
R['miss_vs_none'] = {
    'n_any': int(has['any'].sum()),
    'b_any': float(has[has['any']].b.median()),
    'b_none': float(has[~has['any']].b.median()),
    'p_b': float(stats.mannwhitneyu(has[has['any']].b, has[~has['any']].b).pvalue),
    'ch_any': float(has[has['any']].change.median()),
    'ch_none': float(has[~has['any']].change.median()),
    'p_ch': float(
        stats.mannwhitneyu(has[has['any']].change.dropna(), has[~has['any']].change.dropna()).pvalue
    ),
}

# 3-8. Excluded participant (p161): percentile of its characteristics (collected part only) among the 79.
x161 = d[d.participant == 'p161']
r161 = next(r for r in raw if r['participant'] == 'p161')


def pct(v, arr):
    return float(100 * (np.asarray(arr) < v).mean())


coll79 = comp[~comp.participant.isin(EXCL)]
sess_day = {r['participant']: r['n_sessions'] / 35 for r in raw}
R['excl'] = {
    'valid_days': int(x161.day_ok.sum()),
    'mean_collected': float(x161.collected.mean()),
    'gap_h': float(r161['gaps_gt3min_hours']),
    'pct_collected': pct(x161.collected.mean(), coll79.mean_collected),
    'usage_obs': float(x161.usage.mean()),
    'pct_usage': pct(x161.usage.mean(), A.groupby('participant').usage.mean()),
    'sess_day': sess_day['p161'],
    'pct_sess': pct(sess_day['p161'], [v for k, v in sess_day.items() if k != 'p161']),
    'iv_days': int(iv[iv.participant == 'p161'].days_with_prompt.iloc[0]),
    'dates': [x161.date.min(), x161.date.max()],
}

json.dump(
    R,
    open(OUT / 'results.json', 'w'),
    ensure_ascii=False,
    indent=1,
    default=lambda o: o.item() if hasattr(o, 'item') else str(o),
)
print(
    json.dumps(
        {
            k: R[k]
            for k in [
                'ts',
                'iv',
                'icc_day',
                'trend',
                'gee',
                'sens_b',
                'sens_effect',
                'uncollected',
                'long2h',
                'mad_out',
                'excl',
                'miss_vs_none',
                'prev_day',
                'impossible',
            ]
        },
        ensure_ascii=False,
        indent=0,
        default=str,
    )
)
print(REL.round(3).to_string())
