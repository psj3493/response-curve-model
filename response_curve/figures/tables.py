"""Build the cells of every table of the manuscript (Tables 1-6) and Multimedia Appendix 1 (Tables S1-S13)."""

import numpy as np
import pandas as pd

from static_tables import CAPTIONS, STATIC

BB = [('lstm', 'LSTM'), ('gru', 'GRU'), ('transformer', 'Transformer'), ('tcn', 'TCN')]
TYPES = ['Nonresponder', 'Fading responder', 'Sustained responder']
HN = {
    'plain': 'Standard forecast',
    'direct': 'Baseline-informed forecast',
    'dyncons': 'Response curve model (proposed)',
    'last3_mean': 'Last-3-day mean (primary baseline)',
    'baseline_mean': 'Preintervention mean (reference baseline)',
}


def num(x, d=0):
    """JMIR style: thousands separator only from 5 digits on, and a true minus sign."""
    s = f'{x:,.{d}f}' if abs(round(x, d)) >= 10000 else f'{x:.{d}f}'
    return s.replace('-', '−')


def rng(lo, hi, d=0):
    """Interval 'lo-hi', or 'lo to hi' when a bound is negative."""
    a, b = num(lo, d), num(hi, d)
    return f'{a} to {b}' if '−' in a + b else f'{a}-{b}'


def P(p):
    """P value as printed in the manuscript."""
    if p < 0.001:
        return '<.001'
    s = f'{p:.3f}' if p < 0.01 else f'{p:.2f}'
    return '>.99' if s.startswith('1.00') else s.lstrip('0')


def table2(t1csv):
    t1 = pd.read_csv(t1csv, dtype=str)
    rows = [['Characteristic', 'All (n=79)'] + [f'{t} (n={n})' for t, n in zip(TYPES, (45, 19, 15))] + ['P']]
    for _, r in t1.iterrows():
        rows.append([r['Characteristic'] + ', mean (SD)', r['All']] + [r[t] for t in TYPES] + [r['P']])
    return rows


def table3(cv):
    pe = pd.read_csv(f'{cv}/types/intervention_effect_paired.csv', encoding='utf-8-sig')
    lm = pd.read_csv(f'{cv}/types/intervention_effect_lmm.csv', encoding='utf-8-sig', index_col=0)
    periods = [
        ('early', 'Days 0-6'),
        ('mid', 'Days 7-13'),
        ('late', 'Days 14-20'),
        ('intervention', 'Days 0-20'),
    ]
    rows = [
        [
            'Group',
            'Period',
            'n',
            'Period mean, min',
            'Mean reduction, min',
            'Median reduction, %',
            'P (paired t)',
            'P (Wilcoxon)',
            'Cohen dz',
            'LMM coefficient, min (P)',
        ]
    ]
    for g, gn in [('All', 'All participants')] + [(t, t) for t in TYPES]:
        for pp, pn in periods:
            r = pe[(pe.group == g) & (pe.period == pp)].iloc[0]
            lmm = '—'
            if g == 'All' and pp != 'intervention':
                q = lm.loc[f'{pp} vs baseline']
                lmm = f'{num(q.coef, 1)} ({P(q.p)})'
            rows.append(
                [
                    gn,
                    pn,
                    str(int(r.n)),
                    num(r.mean_cmp),
                    num(r.mean_diff_min, 1),
                    num(r.median_pct_reduction, 1),
                    P(r.p_t),
                    P(r.p_wilcoxon),
                    num(r.cohen_dz, 2),
                    lmm,
                ]
            )
    return rows


def table4(boot):
    ci = pd.read_csv(f'{boot}/bootstrap_ci_metrics.csv')
    c = ci[ci.analysis == 'main']

    def cell(model, metric):
        r = c[(c.model == model) & (c.metric == metric)].iloc[0]
        d = {'MSE': 0, 'MAPE': 1, 'R2': 2}[metric]
        return f'{num(r.estimate, d)}\n({rng(r.lo, r.hi, d)})'

    rows = [
        ['Model'] + ['MSE, min²'] * 4 + ['MAPE, %'] * 4 + ['R²'] * 4,
        ['Model'] + [b[1] for b in BB] * 3,
    ]
    for hd in ['plain', 'direct', 'dyncons']:
        rows.append([HN[hd]] + [cell(f'{bb}|{hd}', m) for m in ['MSE', 'MAPE', 'R2'] for bb, _ in BB])
    # The two baselines do not depend on the backbone (cells merged across backbones in the manuscript).
    for ref in ['last3_mean', 'baseline_mean']:
        rows.append([HN[ref]] + [cell(f'reference|{ref}', m) for m in ['MSE', 'MAPE', 'R2'] for _ in BB])
    return rows


def dm_comparisons(ev):
    """(name, comparison label, source table) of the 4 comparators of the response curve model."""
    dm = pd.read_csv(f'{ev}/dm_test.csv')
    sb = pd.read_csv(f'{ev}/dm_vs_simple_baselines.csv')
    dm, sb = dm[dm.subset == 'all'], sb[sb.subset == 'all']
    return [
        ('Standard forecast', 'plain vs dyncons', dm),
        ('Baseline-informed forecast (primary)', 'direct vs dyncons', dm),
        ('Last-3-day mean (primary baseline)', 'last3_mean vs dyncons', sb),
        ('Preintervention mean (reference baseline)', 'baseline_mean vs dyncons', sb),
    ]


def table5(ev, boot):
    rd = pd.read_csv(f'{boot}/bootstrap_ci_reduction.csv')
    rd = rd[rd.analysis == 'main']
    head = 'Response curve model (with response curve module): change in MSE, min² (%)'
    rows = [
        ['Comparator (without response curve module)'] + [head] * 4,
        ['Comparator (without response curve module)'] + [b[1] for b in BB],
    ]

    def stars(p):
        return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''

    for name, cmp, src in dm_comparisons(ev)[:2]:
        ref = cmp.split(' vs ')[0]
        row = [name]
        for bb, _ in BB:
            x = src[(src.backbone == bb) & (src.comparison == cmp)].iloc[0]
            red = rd[(rd.backbone == bb) & (rd.reference == f'{bb}|{ref}')].reduction_pct.iloc[0]
            row.append(f'{num(-x.mean_d)}{stars(x.p_cluster)} ({num(-red, 1)}%)')
        rows.append(row)
    return rows


def table6(cv):
    st = pd.read_csv(f'{cv}/types/sk_by_type_tests.csv', encoding='utf-8-sig').set_index('variable')
    hdr = [
        'Parameter',
        'Nonresponder (n=45)',
        'Fading responder (n=19)',
        'Sustained responder (n=15)',
        'P (Kruskal-Wallis)',
        'η²H',
        'Non vs fading',
        'Non vs sustained',
        'Fading vs sustained',
    ]
    pairs = [
        'Nonresponder vs Fading responder',
        'Nonresponder vs Sustained responder',
        'Fading responder vs Sustained responder',
    ]
    rows = [hdr]
    for origin, sfx in [('Day 6 origin', 't6'), ('Last origin', 'last')]:
        rows.append([origin] * len(hdr))
        for v, name in [('s', 'Initial response size, s'), ('k', 'Recovery rate, k (1/day)')]:
            r = st.loc[f'{v}_{sfx}']
            # The epsilon2 column is the Kruskal-Wallis effect size (H - g + 1)/(n - g), reported as eta squared H.
            rows.append(
                [name]
                + [f'{r[f"{t}_median"]:.2f} ({r[f"{t}_IQR"]})' for t in TYPES]
                + [P(r.p_KW), num(r.epsilon2, 2)]
                + [P(r[f'{p} p_holm']) for p in pairs]
            )
    return rows


def table_s6(root):
    idf = pd.read_csv(f'{root}/holdout/person_params/param_identifiability.csv', encoding='utf-8-sig')
    rows = [
        [
            'Model',
            'Backbone',
            'Median s',
            'Range of s',
            'Median k',
            'ρ(s, k)',
            'ρ(s, observed early reduction)',
        ]
    ]
    for _, r in idf.drop_duplicates(subset=['s_median', 'rho_s_k']).iterrows():
        bb = r.model.split()[0].upper().replace('TRANSFORMER', 'Transformer')
        name = HN['dyncons'] if 'consistency' in r.model else 'Response curve without consistency loss'
        rows.append(
            [
                name,
                bb,
                num(r.s_median, 2),
                r.s_range,
                num(r.k_median, 2),
                num(r.rho_s_k, 2),
                num(r.rho_s_early_obs, 2),
            ]
        )
    return rows


def table_s7(cv):
    stt = pd.read_csv(f'{cv}/types/sensitivity_types.csv', encoding='utf-8-sig')
    sks = pd.read_csv(f'{cv}/types/sk_by_type_sensitivity.csv', encoding='utf-8-sig')
    rows = [
        [
            'Early threshold',
            'Retention ratio',
            'Nonresponder, n',
            'Fading, n',
            'Sustained, n',
            'Fading among responders, %',
            's (day 6): P, η²H',
            'k (last): P, η²H',
        ]
    ]
    for _, r in stt.iterrows():

        def test(v):
            q = sks[
                (sks.initial_threshold == r.initial_threshold)
                & np.isclose(sks.keep_ratio, r.keep_ratio)
                & (sks.variable == v)
            ]
            return f'{P(q.p_KW.iloc[0])}, {num(q.epsilon2.iloc[0], 2)}' if len(q) else '—'

        rows.append(
            [
                r.initial_threshold,
                f'{r.keep_ratio:.2f}',
                str(r['Nonresponder']),
                str(r['Fading_responder']),
                str(r['Sustained_responder']),
                f'{100 * r["fading_share_among_responders"]:.0f}',
                test('s_t6'),
                test('k_last'),
            ]
        )
    return rows


def table_s8(ev):
    rows = [['Comparator', 'Statistic'] + [b[1] for b in BB]]
    for name, cmp, src in dm_comparisons(ev):
        x = [src[(src.backbone == bb) & (src.comparison == cmp)].iloc[0] for bb, _ in BB]
        rows.append([name, 'Mean loss difference d, min²'] + [num(r.mean_d) for r in x])
        rows.append([name, 't (participant level)'] + [num(r.DM_cluster_t, 2) for r in x])
        rows.append([name, 'P (participant level)'] + [P(r.p_cluster) for r in x])
        rows.append([name, 'P (HAC)'] + [P(r.p_HAC) for r in x])
    return rows


def table_s9(ev):
    t = pd.read_csv(f'{ev}/mse_by_type.csv').set_index(['backbone', 'head'])
    rows = [['Model', 'Backbone', 'Nonresponder', 'Fading', 'Sustained']]
    for hd in ['dyncons', 'direct']:
        for bb, bn in BB:
            rows.append([HN[hd], bn] + [num(t.loc[(bb, hd), c]) for c in TYPES])
    for ref, name in [
        ('last3_mean', 'Last-3-day mean'),
        ('baseline_mean', 'Preintervention mean'),
        ('weighted_average', 'Weighted-average forecast'),
    ]:
        rows.append([name, '—'] + [num(t.loc[('reference', ref), c]) for c in TYPES])
    return rows


def table_s10(ev):
    w = pd.read_csv(f'{ev}/dm_vs_weighted_average.csv').set_index(['backbone', 'head'])
    rows = [
        [
            'Model',
            'Backbone',
            'Median |prediction − b|/b, %',
            'MSE difference vs weighted-average forecast, min² (%)',
            'P',
        ]
    ]
    for hd in ['plain', 'direct', 'dyncons']:
        for bb, bn in BB:
            r = w.loc[(bb, hd)]
            sign = '+' if r.MSE_difference > 0 else ''
            # A P value that rounds to .05 is given to 3 decimals.
            p = f'{r.p_cluster:.3f}'.lstrip('0') if round(r.p_cluster, 2) == 0.05 else P(r.p_cluster)
            rows.append(
                [
                    HN[hd],
                    bn,
                    num(100 * r.median_abs_dev_from_b, 1),
                    f'{sign}{num(r.MSE_difference)} ({sign}{num(r.pct_difference, 1)}%)',
                    p,
                ]
            )
    r = w.loc[('reference', 'weighted_average')]
    rows.append(['Weighted-average forecast', '—', num(100 * r.median_abs_dev_from_b, 1), 'Reference', '—'])
    return rows


def sensitivity(cols, sel, vs_main=None):
    """Rows of one sensitivity table: mean (SD across training runs) of MSE, MAPE, and R2."""
    rows = [['Response curve model'] + list(cols)]
    for m, name, d in [('MSE', 'MSE, min²', 0), ('MAPE', 'MAPE, %', 1), ('R2', 'R²', 3)]:
        rows.append(
            [name]
            + [f'{num(sel(i)[m + "_mean"], d)} ({num(sel(i)[m + "_std"], d)})' for i in range(len(cols))]
        )
    if vs_main:
        rows.append(['P vs main setting'] + [vs_main(i) for i in range(len(cols))])
    return rows


def table_s11(cv):
    im = pd.read_csv(f'{cv}/input_length/metrics_summary.csv')
    il = pd.read_csv(f'{cv}/input_length/dm_test.csv')
    Ls = [3, 5, 7, 14]
    vs = 'response curve model: this length vs 7 days'
    return sensitivity(
        [f'{L} days' + (' (main)' if L == 7 else '') for L in Ls],
        lambda i: im[(im.L == Ls[i]) & (im['head'] == 'dyncons')].iloc[0],
        lambda i: '—' if Ls[i] == 7 else P(il[(il.L == Ls[i]) & (il.comparison == vs)].p_cluster.iloc[0]),
    )


def table_s12(cv):
    hm = pd.read_csv(f'{cv}/horizon/metrics_summary.csv')
    Hs = [1, 3, 5, 7]
    return sensitivity(
        [f'{h} day{"s" if h > 1 else ""}' + (' (main)' if h == 3 else '') for h in Hs],
        lambda i: hm[(hm.subset == 'common') & (hm.h == Hs[i]) & (hm['head'] == 'dyncons')].iloc[0],
    )


def table_s13(cv):
    pm = pd.read_csv(f'{cv}/training_settings/metrics_summary.csv')
    hpd = pd.read_csv(f'{cv}/training_settings/dm_test.csv')
    cs = [
        ('base', 'Main'),
        ('lr0.001', 'Learning rate 0.001'),
        ('lr0.01', 'Learning rate 0.01'),
        ('hid16', 'Hidden size 16/8'),
        ('hid64', 'Hidden size 64/32'),
        ('lam0.3', 'λc 0.3'),
        ('lam3', 'λc 3'),
    ]
    vs = 'vs response curve model (default setting)'
    return sensitivity(
        [lab for _, lab in cs],
        lambda i: pm[(pm.cfg == cs[i][0]) & (pm['head'] == 'dyncons')].iloc[0],
        lambda i: (
            '—'
            if cs[i][0] == 'base'
            else P(hpd[(hpd.cfg == cs[i][0]) & (hpd.comparison == vs)].p_cluster.iloc[0])
        ),
    )


def build(root, boot, t1csv):
    """All tables as {label: dict(caption, rows, note)}, in manuscript order."""
    cv = f'{root}/cv'
    ev = f'{cv}/eval'
    rows = {
        'Table1': STATIC['Table1'],
        'Table2': table2(t1csv),
        'Table3': table3(cv),
        'Table4': table4(boot),
        'Table5': table5(ev, boot),
        'Table6': table6(cv),
        'TableS1': STATIC['TableS1'],
        'TableS2': STATIC['TableS2'],
        'TableS3': STATIC['TableS3'],
        'TableS4': STATIC['TableS4'],
        'TableS5': STATIC['TableS5'],
        'TableS6': table_s6(root),
        'TableS7': table_s7(cv),
        'TableS8': table_s8(ev),
        'TableS9': table_s9(ev),
        'TableS10': table_s10(ev),
        'TableS11': table_s11(cv),
        'TableS12': table_s12(cv),
        'TableS13': table_s13(cv),
    }
    return {k: dict(caption=CAPTIONS[k][0], rows=v, note=CAPTIONS[k][1]) for k, v in rows.items()}
