"""Build the cell contents of every manuscript and appendix table."""

import numpy as np
import pandas as pd


def tables(ROOT, BOOT, T1CSV):
    CV = f'{ROOT}/cv'
    F = f'{CV}/eval'
    TY = {
        'Nonresponder': 'Nonresponder',
        'Fading responder': 'Fading responder',
        'Sustained responder': 'Sustained responder',
    }
    BB = [('lstm', 'LSTM'), ('gru', 'GRU'), ('transformer', 'Transformer'), ('tcn', 'TCN')]
    HN = {
        'plain': 'Standard forecast',
        'direct': 'Baseline-informed forecast',
        'dyncons': 'Response curve model (proposed)',
        'last3_mean': 'Last-3-day mean (primary baseline)',
        'baseline_mean': 'Preintervention mean (reference baseline)',
    }

    def n0(x):
        return f'{x:,.0f}'

    def rng(lo, hi, d=0):
        f = lambda v: f'{v:,.{d}f}'
        return f'{f(lo)} to {f(hi)}' if (lo < 0 or hi < 0) else f'{f(lo)}-{f(hi)}'

    def P(p):
        if p < 0.001:
            return '<.001'
        s = f'{p:.3f}' if p < 0.01 else f'{p:.2f}'
        if s.startswith('1.00'):
            return '>.99'
        return s.lstrip('0')

    T = {}
    # Table 1: comparators ----------
    rows = [
        [
            'Model',
            'Last 7 days of hourly data',
            'Preintervention mean b',
            'Response curve',
            'Consistency loss',
            'Prediction rule and training loss',
        ],
        [
            'Standard forecast',
            '✓',
            '✗',
            '✗',
            '✗',
            'Directly regresses daily use 3 days ahead; MSE on standardized y',
        ],
        [
            'Baseline-informed forecast',
            '✓',
            '✓',
            '✗',
            '✗',
            'Predicts a free relative change o from b: prediction = b × (1 + o); relative squared error loss (Equation S17)',
        ],
        [
            'Response curve model (proposed)',
            '✓',
            '✓',
            '✓',
            '✓',
            'Outputs s and k: prediction = b × [1 − s × exp(−k × t)] (Equation 2); loss of Equation 4 with λc = 1',
        ],
        [
            'Last-3-day mean (primary baseline)',
            '✓',
            '—',
            '—',
            '—',
            'Mean of the 3 most recent days including the forecast origin; no training',
        ],
        [
            'Preintervention mean (reference baseline)',
            '—',
            '✓',
            '—',
            '—',
            'Prediction = b, which assumes no intervention effect; no training',
        ],
    ]
    T['comparators'] = dict(
        caption='Compared models and their components.',
        rows=rows,
        header=1,
        bold=[3],
        shade=[3],
        font=8,
        widths=[3.6, 1.8, 1.9, 1.6, 1.6, 6.0],
        notes='✓: included; ✗: not included; —: not applicable. All 3 learned models share the backbone, input, data split, random seeds, and training settings and were trained with each of the 4 backbones (LSTM, GRU, Transformer, and TCN). LSTM: long short-term memory; GRU: gated recurrent unit; TCN: temporal convolutional network; MSE: mean squared error.',
    )
    # Table 2: participant characteristics ----------
    t1 = pd.read_csv(T1CSV)
    rows = [
        [
            'Characteristic',
            'All (n=79)',
            'Nonresponder (n=45)',
            'Fading responder (n=19)',
            'Sustained responder (n=15)',
        ]
    ]
    for _, r in t1.iterrows():
        rows.append(
            [
                r['Characteristic'] + ', mean (SD)',
                r['All'],
                r['Nonresponder'],
                r['Fading responder'],
                r['Sustained responder'],
            ]
        )
    T['participants'] = dict(
        caption='Preintervention characteristics of the analyzed participants, overall and by observed response type.',
        rows=rows,
        header=1,
        font=8.5,
        widths=[5.6, 2.6, 2.8, 2.8, 2.8],
        notes='Values are participant-level means over valid preintervention days (valid days: over the whole 35-day period). A valid day had at least 90% of hourly logging slots captured. Short checks are screen sessions shorter than 10 seconds. Hedonic apps comprise social networking, video, content, and game categories. Night use is use between 00:00 and 05:59. Response types were defined from observed use only (see Statistical Analysis): nonresponder, early (days 0-6) reduction <10% of b; sustained responder, late (days 14-20) reduction at least half of the early reduction; fading responder, all others. Demographic variables were not available in the usage logs.',
    )
    # Table 3: intervention effect ----------
    pe = pd.read_csv(f'{CV}/types/intervention_effect_paired.csv', encoding='utf-8-sig')
    lm = pd.read_csv(f'{CV}/types/intervention_effect_lmm.csv', encoding='utf-8-sig', index_col=0)
    PER = [('early', 'Days 0-6'), ('mid', 'Days 7-13'), ('late', 'Days 14-20'), ('intervention', 'Days 0-20')]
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
    merges = []
    for g, gn in [
        ('All', 'All participants'),
        ('Nonresponder', 'Nonresponder'),
        ('Fading responder', 'Fading responder'),
        ('Sustained responder', 'Sustained responder'),
    ]:
        r0 = len(rows)
        for k, (pp, pn) in enumerate(PER):
            r = pe[(pe.group == g) & (pe.period == pp)].iloc[0]
            lmm = ''
            if g == 'All' and pp != 'intervention':
                q = lm.loc[f'{pp} vs baseline']
                lmm = f'{q.coef:.1f} ({P(q.p)})'
            rows.append(
                [
                    gn if k == 0 else '',
                    pn,
                    str(int(r.n)),
                    f'{r.mean_cmp:.0f}',
                    f'{r.mean_diff_min:.1f}',
                    f'{r.median_pct_reduction:.1f}',
                    P(r.p_t),
                    P(r.p_wilcoxon),
                    f'{r.cohen_dz:.2f}',
                    lmm or '—',
                ]
            )
        merges.append((r0, 0, r0 + 3, 0))
    T['effect'] = dict(
        caption='Change in daily smartphone use from the preintervention period (79 participants).',
        rows=rows,
        header=1,
        merges=merges,
        font=8,
        widths=[2.8, 1.9, 0.8, 1.6, 1.7, 1.7, 1.5, 1.5, 1.3, 2.4],
        notes="Each participant's mean over the 14 preintervention days (overall mean 600 min) was paired with the mean of each intervention period. Positive reductions indicate less use than before the intervention. Cohen dz: mean difference/SD of differences. LMM: linear mixed-effects model of daily use with period and day-of-week fixed effects and a random intercept per participant, fitted to all daily observations (coefficient negative = reduction). Type-specific tests are descriptive because the types were defined from the same reductions. LMM: linear mixed-effects model.",
    )
    # Table 4: performance with CI ----------
    ci = pd.read_csv(f'{BOOT}/bootstrap_ci_metrics.csv')
    c = ci[ci.analysis == 'main']
    ms = pd.read_csv(f'{F}/metrics_summary.csv')
    ms = ms[ms.subset == 'all']

    def cell(model, metric):
        r = c[(c.model == model) & (c.metric == metric)].iloc[0]
        if metric == 'MSE':
            return f'{n0(r.estimate)}\n({rng(r.lo, r.hi)})'
        if metric == 'MAPE':
            return f'{r.estimate:.1f}\n({rng(r.lo, r.hi, 1)})'
        return f'{r.estimate:.2f}\n({rng(r.lo, r.hi, 2)})'

    rows = [
        ['Model', 'MSE, min²', '', '', '', 'MAPE, %', '', '', '', 'R²', '', '', ''],
        [''] + [b[1] for b in BB] * 3,
    ]
    for hd in ['plain', 'direct', 'dyncons']:
        rows.append([HN[hd]] + [cell(f'{bb}|{hd}', m) for m in ['MSE', 'MAPE', 'R2'] for bb, _ in BB])
    for ref in ['last3_mean', 'baseline_mean']:
        rows.append(
            [HN[ref]] + sum([[cell(f'reference|{ref}', m), '', '', ''] for m in ['MSE', 'MAPE', 'R2']], [])
        )
    merges = [(0, 0, 1, 0), (0, 1, 0, 4), (0, 5, 0, 8), (0, 9, 0, 12)]
    for rr in (5, 6):
        merges += [(rr, 1, rr, 4), (rr, 5, rr, 8), (rr, 9, rr, 12)]
    T['performance'] = dict(
        caption='Out-of-sample predictive performance in participant-level 5-fold cross-validation (1439 samples, 79 participants).',
        rows=rows,
        header=2,
        merges=merges,
        bold=[4],
        shade=[4],
        font=7,
        widths=[3.0] + [1.3] * 12,
        notes='Values are point estimates with 95% CIs in parentheses. Metrics were computed on the pooled out-of-sample predictions of the 5 test folds for each of 5 random seeds and averaged over seeds; CIs are percentile intervals from 2000 participant-level (cluster) bootstrap resamples. Baselines do not depend on the backbone and involve no training, so their cells are merged. Seed-to-seed SDs are given in Table S7 in Multimedia Appendix 1. MSE: mean squared error; MAPE: mean absolute percentage error.',
    )
    # Table 5: reductions ----------
    rd = pd.read_csv(f'{BOOT}/bootstrap_ci_reduction.csv')
    rd = rd[rd.analysis == 'main']
    imp = pd.read_csv(f'{F}/improvement.csv')
    imp = imp[imp.subset == 'all']
    rows = [
        [
            'Reference model',
            'MSE reduction, % (95% CI)',
            '',
            '',
            '',
            'MAPE reduction, %',
            '',
            '',
            '',
            'R² gain',
            '',
            '',
            '',
        ],
        [''] + [b[1] for b in BB] * 3,
    ]
    for ref, nm in [
        ('direct', HN['direct']),
        ('plain', HN['plain']),
        ('last3_mean', HN['last3_mean']),
        ('baseline_mean', HN['baseline_mean']),
    ]:
        row = [nm]
        for bb, _ in BB:
            key = f'{bb}|{ref}' if ref in ('direct', 'plain') else f'reference|{ref}'
            r = rd[(rd.backbone == bb) & (rd.reference == key)].iloc[0]
            row.append(f'{r.reduction_pct:.1f}\n({rng(r.lo, r.hi, 1)})')
        for m in ['MAPE', 'R2']:
            for bb, _ in BB:
                if ref in ('direct', 'plain'):
                    q = imp[(imp.backbone == bb) & (imp.reference == ref)].iloc[0]
                    row.append(f'{q.MAPE_improve_pct:.1f}' if m == 'MAPE' else f'+{q.R2_gain:.2f}')
                else:
                    a = c[(c.model == f'{bb}|dyncons') & (c.metric == m)].estimate.iloc[0]
                    b_ = c[(c.model == f'reference|{ref}') & (c.metric == m)].estimate.iloc[0]
                    row.append(f'{100 * (b_ - a) / b_:.1f}' if m == 'MAPE' else f'{a - b_:+.2f}')
        rows.append(row)
    T['reduction'] = dict(
        caption='Improvement of the response curve model over each reference model.',
        rows=rows,
        header=2,
        merges=[(0, 0, 1, 0), (0, 1, 0, 4), (0, 5, 0, 8), (0, 9, 0, 12)],
        font=7.5,
        widths=[3.4] + [1.25] * 12,
        bold=[2],
        notes='Reduction = 100 × (reference − proposed)/reference, computed on seed-averaged metrics; the comparison with the baseline-informed forecast (bold) is the primary comparison because both models receive the same preintervention mean and use the same relative loss. 95% CIs: participant-level bootstrap (2000 resamples). MSE: mean squared error; MAPE: mean absolute percentage error.',
    )
    # Table 6: DM tests ----------
    dm = pd.read_csv(f'{F}/dm_test.csv')
    dm = dm[dm.subset == 'all']
    sb = pd.read_csv(f'{F}/dm_vs_simple_baselines.csv')
    sb = sb[sb.subset == 'all']
    rows = [['Comparison (reference vs proposed)', 'Statistic'] + [b[1] for b in BB]]
    merges = []
    comps = [
        ('direct vs dyncons', dm, 'Baseline-informed forecast (primary)'),
        ('plain vs dyncons', dm, 'Standard forecast'),
        ('last3_mean vs dyncons', sb, 'Last-3-day mean (primary baseline)'),
        ('baseline_mean vs dyncons', sb, 'Preintervention mean (reference baseline)'),
    ]
    for cmp, src, nm in comps:
        r0 = len(rows)
        stats = []
        for bb, _ in BB:
            stats.append(src[(src.backbone == bb) & (src.comparison == cmp)].iloc[0])
        rows.append([nm, 'Mean loss difference d, min²'] + [n0(s.mean_d) for s in stats])
        rows.append(['', 't (participant level)'] + [f'{s.DM_cluster_t:.2f}' for s in stats])
        rows.append(['', 'P (participant level)'] + [P(s.p_cluster) for s in stats])
        rows.append(['', 'P (HAC)'] + [P(s.p_HAC) for s in stats])
        rows.append(
            ['', 'Participants favoring proposed, n/N'] + [f'{int(s.people_dyn_better)}/79' for s in stats]
        )
        merges.append((r0, 0, r0 + 4, 0))
    T['dm'] = dict(
        caption='Diebold-Mariano tests of the response curve model against each reference model.',
        rows=rows,
        header=1,
        merges=merges,
        font=8,
        widths=[4.4, 4.6, 1.9, 1.9, 2.0, 1.9],
        notes='d is the squared error of the reference minus that of the response curve model, averaged over seeds; d>0 favors the response curve model. Participant level (primary): 1-sample t test on 79 participant means of d. HAC: sample-level Diebold-Mariano test with Newey-West variance (lag 2) and the Harvey-Leybourne-Newbold small-sample correction. HAC: heteroskedasticity and autocorrelation consistent.',
    )
    # Table 7: backbone ranking ----------
    bd = pd.read_csv(f'{F}/dm_between_backbones.csv')
    rows = [
        ['Comparison of response curve models', 'Mean d, min²', 't', 'P', 'First backbone more accurate, n/N']
    ]
    for _, r in bd.iterrows():
        rows.append([f'{r.A} vs {r.B}', n0(r.mean_d), f'{r.t:.2f}', P(r.p), f'{int(r.A_better)}/79'])
    T['backbones'] = dict(
        caption='Participant-level Diebold-Mariano tests between backbones (response curve model).',
        rows=rows,
        header=1,
        font=8.5,
        widths=[5.2, 2.4, 1.6, 1.6, 4.4],
        notes='d = squared error of the second backbone minus that of the first, averaged over seeds and then within participants; d>0 favors the first backbone. Mean squared errors: GRU 26,119; Transformer 27,263; LSTM 27,443; TCN 29,466 min².',
    )
    # Table 8: sensitivity summary ----------
    il = pd.read_csv(f'{CV}/input_length/dm_test.csv')
    hz = pd.read_csv(f'{CV}/horizon/dm_test.csv')
    rdall = pd.read_csv(f'{BOOT}/bootstrap_ci_reduction.csv')
    T['_il_cols'] = list(il.columns)
    T['_hz_cols'] = list(hz.columns)
    T['_il'] = il
    T['_hz'] = hz
    T['_rd'] = rdall
    # Table 9: s, k by type ----------
    st = pd.read_csv(f'{CV}/types/sk_by_type_tests.csv', encoding='utf-8-sig')
    rows = [
        [
            'Parameter',
            'Nonresponder (n=44)',
            'Fading responder (n=19)',
            'Sustained responder (n=15)',
            'P (Kruskal-Wallis)',
            'ε²',
            'Non vs fading',
            'Non vs sustained',
            'Fading vs sustained',
        ]
    ]
    VN = {
        's_t6': 's, day 6 origin',
        'k_t6': 'k, day 6 origin (1/day)',
        's_last': 's, last origin',
        'k_last': 'k, last origin (1/day)',
        'half_life_last': 'Half-life, last origin (days)',
    }
    for _, r in st.iterrows():
        rows.append(
            [
                VN[r.variable],
                f'{r["Nonresponder_median"]:.2f} ({r["Nonresponder_IQR"]})',
                f'{r["Fading responder_median"]:.2f} ({r["Fading responder_IQR"]})',
                f'{r["Sustained responder_median"]:.2f} ({r["Sustained responder_IQR"]})',
                P(r.p_KW),
                f'{r.epsilon2:.2f}',
                P(r['Nonresponder vs Fading responder p_holm']),
                P(r['Nonresponder vs Sustained responder p_holm']),
                P(r['Fading responder vs Sustained responder p_holm']),
            ]
        )
    T['sk'] = dict(
        caption='Out-of-sample individual parameters by observed response type (LSTM response curve model, 78 participants).',
        rows=rows,
        header=1,
        font=7.5,
        widths=[3.2, 2.2, 2.2, 2.2, 1.6, 1.0, 1.5, 1.6, 1.6],
        notes="Values are medians (IQR) of seed-averaged estimates; each participant's estimates come from the cross-validation fold in which the participant was in the test set. One nonresponder had no day 6 forecast origin. Pairwise P values: Mann-Whitney tests with Holm correction. Last origin: each participant's last available forecast origin (mostly intervention day 17). Half-life = ln 2/k. IQR: interquartile range.",
    )
    return T


def more_tables(ROOT, BOOT, T):
    CV = f'{ROOT}/cv'
    F = f'{CV}/eval'
    BB = [('lstm', 'LSTM'), ('gru', 'GRU'), ('transformer', 'Transformer'), ('tcn', 'TCN')]

    def P(p):
        if p < 0.001:
            return '<.001'
        s = f'{p:.3f}' if p < 0.01 else f'{p:.2f}'
        return '>.99' if s.startswith('1.00') else s.lstrip('0')

    def rng(lo, hi, d=1):
        f = lambda v: f'{v:,.{d}f}'
        return f'{f(lo)} to {f(hi)}' if (lo < 0 or hi < 0) else f'{f(lo)}-{f(hi)}'

    il, hz, rd = T.pop('_il'), T.pop('_hz'), T.pop('_rd')
    T.pop('_il_cols')
    T.pop('_hz_cols')
    ILC = {
        'direct': 'response curve model vs baseline-informed forecast',
        'last3_mean': 'response curve model vs last-3-day mean',
        'baseline_mean': 'response curve model vs preintervention mean',
    }
    HZC = {
        'direct': 'baseline-informed forecast',
        'last3_mean': 'last-3-day mean',
        'baseline_mean': 'preintervention mean',
    }
    rows = [
        [
            'Setting',
            'Samples',
            'vs baseline-informed forecast',
            '',
            'vs last-3-day mean',
            '',
            'vs preintervention mean',
            '',
        ],
        [
            '',
            '',
            'MSE reduction, % (95% CI)',
            'P',
            'MSE reduction, % (95% CI)',
            'P',
            'MSE reduction, % (95% CI)',
            'P',
        ],
    ]

    def addrow(label, an, n, getp):
        row = [label, f'{n:,}']
        for ref in ['direct', 'last3_mean', 'baseline_mean']:
            r = rd[(rd.analysis == an) & (rd.reference == ref)].iloc[0]
            row += [f'{r.reduction_pct:.1f} ({rng(r.lo, r.hi)})', P(getp(ref))]
        rows.append(row)

    for L in [3, 5, 7, 14]:
        addrow(
            f'Input {L} days{" (main)" if L == 7 else ""}',
            f'inputlen_{L}',
            1439,
            lambda ref: il[(il.L == L) & (il.comparison == ILC[ref])].p_cluster.iloc[0],
        )
    for h in [1, 3, 5, 7]:
        n = int(hz[(hz.subset == 'common') & (hz.h == h)].n_samples.iloc[0])
        addrow(
            f'Horizon {h} days{" (main)" if h == 3 else ""}, common origins',
            f'horizon_{h}_common',
            n,
            lambda ref: hz[(hz.subset == 'common') & (hz.h == h) & (hz.reference == HZC[ref])].p_cluster.iloc[
                0
            ],
        )
    T['sensitivity'] = dict(
        caption='Sensitivity of the main comparisons to input length and forecast horizon (GRU backbone).',
        rows=rows,
        header=2,
        merges=[(0, 0, 1, 0), (0, 1, 1, 1), (0, 2, 0, 3), (0, 4, 0, 5), (0, 6, 0, 7)],
        bold=[4, 7],
        font=7.5,
        widths=[4.2, 1.3, 2.6, 1.0, 2.6, 1.0, 2.6, 1.0],
        notes='All settings used the same participant-level 5-fold split, 5 seeds, and 100 epochs; input length used a 3-day horizon, and horizon analyses used a 7-day input. Horizon rows use the 1037 forecast origins (intervention days −1 to 13) available for every horizon; results on all available origins per horizon are in Table S12 in Multimedia Appendix 1. P: participant-level Diebold-Mariano test. 95% CIs: participant-level bootstrap. MSE: mean squared error.',
    )
    # Appendix tables ----------------
    A = {}
    # S1 TRIPOD+AI
    items = [
        (
            '1',
            'Title',
            'Identify the study as developing or evaluating a prediction model, the target population, and the outcome',
            'Title',
        ),
        ('2', 'Abstract', 'See TRIPOD+AI for Abstracts', 'Abstract'),
        (
            '3a-3c',
            'Introduction',
            'Health care context, rationale, target population and intended use, known inequalities',
            'Introduction',
        ),
        ('4', 'Objectives', 'Specify development and/or evaluation', 'Introduction; Section 3.1'),
        (
            '5a, 5b',
            'Data',
            'Data sources and their representativeness; dates of data collection',
            'Section 3.2',
        ),
        (
            '6a-6c',
            'Participants',
            'Setting; eligibility criteria; treatments (intervention) received',
            'Section 3.2',
        ),
        ('7', 'Data preparation', 'Preprocessing and data quality checks', 'Section 3.4; Appendix B'),
        (
            '8a-8c',
            'Outcome',
            'Definition and timing of the predicted outcome; assessor and blinding',
            'Sections 3.3-3.4 (outcome is device-logged, no assessor)',
        ),
        ('9a-9c', 'Predictors', 'Choice and definition of predictors', 'Section 3.4; Table S3'),
        ('10', 'Sample size', 'How the study size was arrived at', 'Sections 3.2 and 3.7; Discussion'),
        ('11', 'Missing data', 'Handling of missing data', 'Section 3.4; Appendix B'),
        ('12a', 'Analytical methods', 'Data use and partitioning', 'Section 3.7; Figure 4'),
        ('12b', 'Analytical methods', 'Handling of predictors (scaling, transformation)', 'Section 3.4'),
        (
            '12c',
            'Analytical methods',
            'Model type, rationale, building steps, hyperparameters, internal validation',
            'Sections 3.5-3.7 (Figure 3); Appendix E (Figure S2, Table S6)',
        ),
        (
            '12d',
            'Analytical methods',
            'Heterogeneity across clusters',
            'Section 3.8 (participant-level tests); Section 4.4',
        ),
        ('12e', 'Analytical methods', 'Performance measures and model comparison', 'Section 3.8'),
        (
            '12f, 12g',
            'Analytical methods',
            'Model updating; calculation of predictions for evaluation',
            'Not applicable (no updating); Section 3.7',
        ),
        ('13', 'Class imbalance', 'Methods for class imbalance', 'Not applicable (continuous outcome)'),
        (
            '14',
            'Fairness',
            'Approaches to model fairness',
            'Performance by response type (Section 4.4); demographic data unavailable',
        ),
        ('15', 'Model output', 'Output and any thresholds', 'Sections 3.3 and 3.5 (minutes per day; s, k)'),
        (
            '16',
            'Training vs evaluation',
            'Differences between development and evaluation data',
            'Section 3.7 (same population, participant-level split)',
        ),
        ('17', 'Ethical approval', 'Ethics committee and consent', 'Section 3.10'),
        (
            '18a-18d',
            'Open science',
            'Funding; conflicts; protocol; registration',
            'Funding; Conflicts of Interest; protocol and registration: [not registered / registration number]',
        ),
        ('18e, 18f', 'Open science', 'Data and code availability', 'Section 3.7; Data Availability'),
        (
            '19',
            'Patient and public involvement',
            'Involvement statement',
            '[Patient and public involvement statement]',
        ),
        (
            '20a-20c',
            'Participants (results)',
            'Flow, characteristics, development vs evaluation comparison',
            'Figure 2; Table 2; Sections 3.2 and 4.1',
        ),
        (
            '21',
            'Model development',
            'Numbers of participants and outcomes in each analysis',
            'Section 4; table notes',
        ),
        (
            '22',
            'Model specification',
            'Full model or code',
            'Section 3.5; Appendix E (Equations S10-S18); code availability (Section 3.7)',
        ),
        (
            '23a, 23b',
            'Model performance',
            'Performance with CIs, including subgroups and clusters',
            'Tables 4-6; Table S8; Figure 6',
        ),
        ('24', 'Model updating', 'Results of model updating', 'Not applicable'),
        ('25-27c', 'Discussion', 'Interpretation, limitations, usability, next steps', 'Discussion'),
    ]
    A['tripod'] = dict(
        caption='TRIPOD+AI checklist and location in the manuscript.',
        rows=[['Item', 'Section', 'Checklist content (abbreviated)', 'Location']] + [list(i) for i in items],
        header=1,
        font=7.5,
        widths=[1.4, 2.8, 7.0, 5.4],
        notes='Items abbreviated from Collins et al (TRIPOD+AI, 2024). Locations refer to sections of the main text.',
    )
    # S2 data quality.
    q = [
        (
            'Completeness',
            'Valid day: ≥90% of hourly slots captured',
            '96.2% of person-days valid; 43 participants complete for 35 days; 5 participants >20% missing days; longest run of missing days 4',
        ),
        (
            'Plausibility',
            'Impossible values (>60 min/hour, >1440 min/day, negative values, short checks > sessions)',
            '0 occurrences',
        ),
        (
            'Reproducibility',
            'Daily use recomputed from raw logs vs preprocessed values',
            '2660 valid days; maximum difference 0.0005 min',
        ),
        ('Outliers', 'Within-person robust z (median/MAD) >3.5', '15 days (0.56%), retained and listed'),
        (
            'Test-retest reliability',
            'ICC(2,1) between preintervention weeks 1 and 2',
            'Daily use 0.90 (95% CI 0.86-0.94); sessions, short checks, hedonic use 0.86-0.93',
        ),
        (
            'Reliability of b',
            'Single-day ICC and Spearman-Brown for a 14-day mean',
            'Single day 0.61; 14-day mean 0.96; 7-day mean 0.92',
        ),
        (
            'Baseline stability',
            'Linear trend over the 14 preintervention days',
            '1.21 min/day (95% CI −1.19 to 3.61), P=.32; no participant with a significant trend after FDR correction',
        ),
        ('Day-of-week effect', 'Weekend vs weekday, mixed model', '−42.9 min/day on weekends, P<.001'),
        (
            'Missingness mechanism',
            'Logistic mixed model of missing days',
            'Unrelated to period (P=.52); higher with higher baseline use (OR 1.78 per SD, P=.006)',
        ),
        (
            'Long sessions',
            'Screen sessions >2 hours',
            '21.1% of use time; app switches during sessions (median 20.1/hour) indicate active use; excluding them still yields a significant first-week reduction (−31.7 min, P<.001)',
        ),
    ]
    A['quality'] = dict(
        caption='Data quality checks of the smartphone usage logs (79 participants).',
        rows=[['Check', 'Criterion', 'Result']] + [list(x) for x in q],
        header=1,
        font=8,
        widths=[3.2, 5.6, 7.8],
        notes='Summarized from the data validation report of this study. ICC: intraclass correlation coefficient; MAD: median absolute deviation; FDR: false discovery rate; OR: odds ratio.',
    )
    # S3 features
    fe = [
        ('Use time', 'Minutes the screen was on within the hour (screen-on to screen-off)', 'min'),
        ('Sessions', 'Screen sessions started within the hour', 'count'),
        ('Short checks', 'Sessions shorter than 10 seconds', 'count'),
        ('Hedonic use', 'Foreground time of social networking, video, content, and game apps', 'min'),
        ('Time of day (sine, cosine)', 'sin(2πh/24), cos(2πh/24) for hour h', '—'),
        ('Weekend', '1 on Saturday or Sunday', 'binary'),
        ('Intervention', '1 on intervention days (t ≥ 0)', 'binary'),
    ]
    A['features'] = dict(
        caption='Hourly input features (8 per hour; time of day encoded by 2 features).',
        rows=[['Feature', 'Definition', 'Unit']] + [list(x) for x in fe],
        header=1,
        font=8.5,
        widths=[4.0, 10.2, 2.0],
        notes='Features were standardized with the mean and SD of the training participants of each fold. Missing hourly slots were set to 0 after standardization (that is, to the training mean). The outcome (daily use) is the daily sum of hourly use time.',
    )
    # S4 architecture
    ar = [
        (
            'LSTM',
            '1-layer LSTM (hidden 16) over 24 hours; last hidden state',
            '1-layer LSTM (hidden 32) over 7 days; last hidden state',
            '8,658',
        ),
        (
            'GRU',
            '1-layer GRU (hidden 16); last hidden state',
            '1-layer GRU (hidden 32); last hidden state',
            '6,642',
        ),
        (
            'Transformer',
            'Linear projection to 16, learned positional embedding, 2 encoder layers (4 heads, feed-forward 32, no dropout), mean pooling',
            'Same design with width 32 (feed-forward 64)',
            '23,426',
        ),
        (
            'TCN',
            '3 causal 1D convolutions (kernel 3, dilation 1, 2, 4; width 16) with ReLU and a 1×1 residual; last time step',
            'Same design with width 32',
            '11,026',
        ),
    ]
    A['arch'] = dict(
        caption='Backbone architectures and number of trainable parameters (response curve model).',
        rows=[
            ['Backbone', 'Day encoder (24 hourly steps)', 'Sequence encoder (7 day vectors)', 'Parameters, n']
        ]
        + [list(x) for x in ar],
        header=1,
        font=8,
        widths=[2.2, 6.0, 5.6, 2.2],
        notes='All models share the output MLP (input: person vector, ln(b/300), τ/7 [plus (τ+3)/7 for the baseline-informed forecast]; 16 hidden units, ReLU; 2 outputs for the response curve model and 1 otherwise) and the training settings: Adam (learning rate 0.003, weight decay 0.0001), batch size 64, gradient norm clipping at 5, 100 epochs without early stopping, 5 random seeds per fold, k upper bound 3/day. The TCN receptive field is 15 hourly steps.',
    )
    # S5 identifiability
    idf = pd.read_csv(f'{ROOT}/holdout/person_params/param_identifiability.csv', encoding='utf-8-sig')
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
        nm = (
            'Response curve model (proposed)'
            if 'consistency' in r.model
            else 'Response curve without consistency loss'
        )
        rows.append(
            [
                nm,
                bb,
                f'{r.s_median:.2f}',
                r.s_range,
                f'{r.k_median:.2f}',
                f'{r.rho_s_k:.2f}',
                f'{r.rho_s_early_obs:.2f}',
            ]
        )
    A['ident'] = dict(
        caption='Identifiability of s and k with and without the consistency loss (hold-out test set, 19 participants, day 6 origin).',
        rows=rows,
        header=1,
        bold=[1],
        font=8,
        widths=[5.0, 2.2, 1.6, 2.0, 1.6, 1.6, 2.8],
        notes='Preliminary participant-level hold-out analysis (60 training and 19 test participants) carried out before the cross-validation. ρ: Spearman rank correlation. Observed mean early reduction was about 10%.',
    )
    # S6 type thresholds.
    stt = pd.read_csv(f'{CV}/types/sensitivity_types.csv', encoding='utf-8-sig')
    sks = pd.read_csv(f'{CV}/types/sk_by_type_sensitivity.csv', encoding='utf-8-sig')
    rows = [
        [
            'Early threshold',
            'Retention ratio',
            'Nonresponder, n',
            'Fading, n',
            'Sustained, n',
            'Fading among responders, %',
            's (day 6): P, ε²',
            'k (last): P, ε²',
        ]
    ]
    for _, r in stt.iterrows():

        def sk(v):
            q = sks[
                (sks.initial_threshold == r.initial_threshold)
                & (np.isclose(sks.keep_ratio, r.keep_ratio))
                & (sks.variable == v)
            ]
            return f'{P(q.p_KW.iloc[0])}, {q.epsilon2.iloc[0]:.2f}' if len(q) else '—'

        rows.append(
            [
                r.initial_threshold,
                f'{r.keep_ratio:.2f}',
                str(r['Nonresponder']),
                str(r['Fading_responder']),
                str(r['Sustained_responder']),
                f'{100 * r["fading_share_among_responders"]:.0f}',
                sk('s_t6'),
                sk('k_last'),
            ]
        )
    bi = [i for i, r in enumerate(rows) if r[0] == '10%' and r[1] == '0.50']
    A['types'] = dict(
        caption='Sensitivity of the response type definition to its thresholds.',
        rows=rows,
        header=1,
        bold=bi,
        font=8,
        widths=[1.8, 1.8, 2.0, 1.6, 1.8, 2.6, 2.4, 2.4],
        notes='Early threshold: minimum early (days 0-6) reduction to count as a responder. Retention ratio: minimum ratio of late (days 14-20) to early reduction to count as sustained. The main definition (10%, 0.50) is in bold. s and k tests: Kruskal-Wallis across the 3 types using out-of-sample estimates; not computed for the 20% threshold.',
    )
    # S7 people better by type.
    pb = pd.read_csv(f'{F}/people_better_by_type.csv')
    TY = [
        ('Nonresponder', 'Nonresponder', 45),
        ('Fading responder', 'Fading responder', 19),
        ('Sustained responder', 'Sustained responder', 15),
    ]
    rows = [['Reference', 'Observed type'] + [b[1] for b in BB]]
    merges = []
    for ref, nm in [
        ('last3_mean', 'Last-3-day mean (primary baseline)'),
        ('baseline_mean', 'Preintervention mean (reference baseline)'),
    ]:
        r0 = len(rows)
        tot = {bb: 0 for bb, _ in BB}
        for t, tn, n in TY:
            row = [nm if t == 'Nonresponder' else '', f'{tn} (n={n})']
            for bb, _ in BB:
                v = int(pb[(pb.backbone == bb) & (pb.reference == ref) & (pb.type == t)].model_better.iloc[0])
                tot[bb] += v
                row.append(str(v))
            rows.append(row)
        rows.append(['', 'All (n=79)'] + [str(tot[bb]) for bb, _ in BB])
        merges.append((r0, 0, r0 + 3, 0))
    A['bytype'] = dict(
        caption='Participants for whom the response curve model was more accurate than each baseline, by observed response type.',
        rows=rows,
        header=1,
        merges=merges,
        font=8.5,
        widths=[4.8, 4.0, 1.8, 1.8, 2.2, 1.8],
        notes='A participant was counted when their mean squared error over all forecast origins was lower for the response curve model (seed-averaged predictions).',
    )
    # S8 seed variability.
    ms = pd.read_csv(f'{F}/metrics_summary.csv')
    ms = ms[ms.subset == 'all']
    HN = {
        'plain': 'Standard forecast',
        'direct': 'Baseline-informed forecast',
        'dyncons': 'Response curve model (proposed)',
    }
    rows = [['Model', 'Backbone', 'MSE, mean (SD)', 'MAPE, %, mean (SD)', 'R², mean (SD)']]
    merges = []
    for hd in ['plain', 'direct', 'dyncons']:
        r0 = len(rows)
        for i, (bb, bn) in enumerate(BB):
            r = ms[(ms.backbone == bb) & (ms['head'] == hd)].iloc[0]
            rows.append(
                [
                    HN[hd] if i == 0 else '',
                    bn,
                    f'{r.MSE_mean:,.0f} ({r.MSE_std:,.0f})',
                    f'{r.MAPE_mean:.1f} ({r.MAPE_std:.1f})',
                    f'{r.R2_mean:.3f} ({r.R2_std:.3f})',
                ]
            )
        merges.append((r0, 0, r0 + 3, 0))
    A['seeds'] = dict(
        caption='Variability of performance across the 5 random seeds.',
        rows=rows,
        header=1,
        merges=merges,
        bold=list(range(9, 13)),
        font=8.5,
        widths=[5.0, 2.4, 3.2, 3.2, 2.8],
        notes='SD across seeds of the pooled out-of-sample metric. MSE: mean squared error; MAPE: mean absolute percentage error.',
    )
    # S9 error breakdown.
    eb = pd.read_csv(f'{F}/error_breakdown.csv')
    cols = [
        ('phase:origin -1 to 6', 'Origin −1 to 6'),
        ('phase:origin 7 to 17', 'Origin 7 to 17'),
        ('wk:weekday', 'Weekday target'),
        ('wk:weekend', 'Weekend target'),
        ('type:Nonresponder', 'Nonresponder'),
        ('type:Fading responder', 'Fading'),
        ('type:Sustained responder', 'Sustained'),
    ]
    rows = [['Model', 'Backbone'] + [c[1] for c in cols]]
    merges = []
    for hd in ['dyncons', 'direct']:
        r0 = len(rows)
        for i, (bb, bn) in enumerate(BB):
            r = eb[(eb.backbone == bb) & (eb['head'] == hd)].iloc[0]
            rows.append([HN[hd] if i == 0 else '', bn] + [f'{r[c]:,.0f}' for c, _ in cols])
        merges.append((r0, 0, r0 + 3, 0))
    for ref, nm in [('last3_mean', 'Last-3-day mean'), ('baseline_mean', 'Preintervention mean')]:
        r = eb[(eb.backbone == 'reference') & (eb['head'] == ref)].iloc[0]
        rows.append([nm, '—'] + [f'{r[c]:,.0f}' for c, _ in cols])
    A['breakdown'] = dict(
        caption='Mean squared error (min²) by forecast origin period, target day of week, and observed response type.',
        rows=rows,
        header=1,
        merges=merges,
        bold=list(range(1, 5)),
        font=7.5,
        widths=[3.6, 1.9, 1.6, 1.6, 1.6, 1.6, 1.7, 1.5, 1.5],
        notes='Computed from seed-averaged predictions, so values are slightly lower than the seed-averaged metrics in Table 4. Fading: fading responder; Sustained: sustained responder.',
    )
    # S10 shrinkage
    sh = pd.read_csv(f'{F}/shrinkage_toward_b.csv')
    rows = [
        [
            'Model',
            'Backbone',
            'Median |prediction − b|/b, %',
            'Correlation of predicted and observed deviation from b',
        ]
    ]
    merges = []
    for hd in ['plain', 'direct', 'dyncons']:
        r0 = len(rows)
        for i, (bb, bn) in enumerate(BB):
            r = sh[(sh.backbone == bb) & (sh['head'] == hd)].iloc[0]
            rows.append(
                [
                    HN[hd] if i == 0 else '',
                    bn,
                    f'{100 * r.median_abs_dev_from_b:.1f}',
                    f'{r.corr_predDev_obsDev:.2f}',
                ]
            )
        merges.append((r0, 0, r0 + 3, 0))
    A['shrink'] = dict(
        caption='Distance of predictions from the preintervention mean b and agreement in the direction of change.',
        rows=rows,
        header=1,
        merges=merges,
        bold=list(range(9, 13)),
        font=8.5,
        widths=[5.0, 2.4, 3.4, 5.8],
        notes='Deviation from b: (prediction − b)/b for predictions and (y − b)/b for observations; Pearson correlation across the 1439 samples (seed-averaged predictions). The median observed absolute deviation was about 20%.',
    )
    # S11 input length metrics.
    im = pd.read_csv(f'{CV}/input_length/metrics_summary.csv')
    rows = [['Model', 'Metric', '3 days', '5 days', '7 days (main)', '14 days']]
    merges = []
    for hd, nm in [('direct', 'Baseline-informed forecast'), ('dyncons', 'Response curve model (proposed)')]:
        r0 = len(rows)
        for m, mn, f in [
            ('MSE', 'MSE, min²', '{:,.0f} ({:,.0f})'),
            ('MAPE', 'MAPE, %', '{:.1f} ({:.1f})'),
            ('R2', 'R²', '{:.3f} ({:.3f})'),
        ]:
            row = [nm if m == 'MSE' else '', mn]
            for L in [3, 5, 7, 14]:
                r = im[(im.L == L) & (im['head'] == hd)].iloc[0]
                row.append(f.format(r[f'{m}_mean'], r[f'{m}_std']))
            rows.append(row)
        merges.append((r0, 0, r0 + 2, 0))
    for ref, nm in [('last3_mean', 'Last-3-day mean'), ('baseline_mean', 'Preintervention mean')]:
        r = im[(im.L == 0) & (im['head'] == ref)].iloc[0]
        rows.append(
            [nm, 'MSE / MAPE / R²', f'{r.MSE_mean:,.0f} / {r.MAPE_mean:.1f} / {r.R2_mean:.3f}', '', '', '']
        )
        merges.append((len(rows) - 1, 2, len(rows) - 1, 5))
    rows.append(
        ['Response curve model vs its 7-day version', 'Mean d (P)']
        + [
            f'{il[(il.L == L) & (il.comparison == "response curve model: this length vs 7 days")].mean_d.iloc[0]:,.0f} ({P(il[(il.L == L) & (il.comparison == "response curve model: this length vs 7 days")].p_cluster.iloc[0])})'
            if L != 7
            else '—'
            for L in [3, 5, 7, 14]
        ]
    )
    rows.append(
        ['Baseline-informed forecast vs its 7-day version', 'Mean d (P)']
        + [
            f'{il[(il.L == L) & (il.comparison == "baseline-informed forecast: this length vs 7 days")].mean_d.iloc[0]:,.0f} ({P(il[(il.L == L) & (il.comparison == "baseline-informed forecast: this length vs 7 days")].p_cluster.iloc[0])})'
            if L != 7
            else '—'
            for L in [3, 5, 7, 14]
        ]
    )
    A['inputlen'] = dict(
        caption='Performance by input length (GRU, horizon 3 days, 1439 samples).',
        rows=rows,
        header=1,
        merges=merges,
        bold=[4, 5, 6],
        font=8,
        widths=[4.8, 2.6, 2.3, 2.3, 2.3, 2.3],
        notes='Mean (SD across 5 seeds). In the last 2 rows, d = squared error of the 7-day model minus that of the model with the given input length (negative: the 7-day input is more accurate), with participant-level Diebold-Mariano P values.',
    )
    # S12 horizon
    hm = pd.read_csv(f'{CV}/horizon/metrics_summary.csv')
    rows = [['Sample set', 'Model', '1 day', '3 days (main)', '5 days', '7 days']]
    merges = []
    for sub, sn in [('common', 'Common origins (1037)'), ('all', 'All origins per horizon')]:
        r0 = len(rows)
        for hd, nm in [
            ('direct', 'Baseline-informed forecast'),
            ('dyncons', 'Response curve model'),
            ('last3_mean', 'Last-3-day mean'),
            ('baseline_mean', 'Preintervention mean'),
        ]:
            row = [sn if hd == 'direct' else '', nm]
            for h in [1, 3, 5, 7]:
                r = hm[(hm.subset == sub) & (hm.h == h) & (hm['head'] == hd)].iloc[0]
                row.append(f'{r.MSE_mean:,.0f}' + (f' ({r.MSE_std:,.0f})' if r.MSE_std > 0 else ''))
            rows.append(row)
        if sub == 'all':
            rows.append(
                ['', 'Samples, n']
                + [f'{int(hm[(hm.subset == "all") & (hm.h == h)].n_mean.iloc[0]):,}' for h in [1, 3, 5, 7]]
            )
        merges.append((r0, 0, len(rows) - 1, 0))
    for sub, sn in [('common', 'Common'), ('all', 'All')]:
        for ref, nm in [
            ('baseline-informed forecast', 'vs baseline-informed'),
            ('last-3-day mean', 'vs last-3-day mean'),
            ('preintervention mean', 'vs preintervention mean'),
        ]:
            row = [f'P, {sn.lower()} origins' if ref == 'baseline-informed forecast' else '', nm]
            for h in [1, 3, 5, 7]:
                q = hz[(hz.subset == sub) & (hz.h == h) & (hz.reference == ref)].iloc[0]
                row.append(f'{q.MSE_reduction_pct:.1f}% ({P(q.p_cluster)})')
            rows.append(row)
        merges.append((len(rows) - 3, 0, len(rows) - 1, 0))
    A['horizon'] = dict(
        caption='Mean squared error by forecast horizon (GRU, input 7 days) and comparisons of the response curve model.',
        rows=rows,
        header=1,
        merges=merges,
        font=7.5,
        widths=[3.4, 4.0, 2.3, 2.3, 2.3, 2.3],
        notes='Upper rows: MSE in min², mean (SD across 5 seeds); baselines have no SD. Lower rows: MSE reduction by the response curve model (computed on seed-averaged predictions) and participant-level Diebold-Mariano P. Absolute errors are not compared across horizons because target days differ.',
    )
    return T, A


def theory_table():
    """Table S4: theoretical grounds of the model components (English; citation keys in braces are numbered by the builder)."""
    rows = [
        ['Component', 'Meaning in the model', 'Theoretical and empirical grounds'],
        [
            'b (fixed)',
            'Usual (habitual) use level; equilibrium of the dynamic system',
            'Habit theory {wood}; habitual nature of smartphone checking {oulasvirta}; measurement reliability of the 14-day mean 0.96 (Appendix B)',
        ],
        [
            's',
            'Initial departure from the equilibrium right after the intervention starts (initial response size)',
            'Initiation and maintenance of behavior change are distinct processes {kwasnicka}; individual differences in response to use-reduction strategies {zimmermann}',
        ],
        [
            'k',
            'Rate at which the departure disappears (recovery rate; fading of the response)',
            'Inhibitory learning and relapse {bouton}; habituation to repeated stimuli {rankin}{nahum}; waning effects of digital interventions {klasnja}{pieh}',
        ],
        [
            'Exponential form',
            'First-order return in proportion to the remaining gap',
            'Habit formation curves {lally}; exponential law of practice {heathcote}; error-proportional habit update {miller}; first-order dynamic models of behavior and drug response {martin}{dayneka}',
        ],
    ]
    return dict(
        caption='Theoretical grounds of the components of the response curve (Equation 2 of the main text).',
        rows=rows,
        header=1,
        font=8,
        widths=[2.6, 5.2, 8.6],
        notes='b: preintervention 14-day mean; s: initial response size; k: recovery rate (1/day).',
    )
