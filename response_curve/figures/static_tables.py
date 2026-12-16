"""Captions, notes, and fixed (descriptive) tables of the manuscript and Multimedia Appendix 1."""

# Caption and note of every table, as printed in the manuscript.
CAPTIONS = {
    'Table1': (
        'Compared models and their components.',
        '✓: included; ✗: not included; —: not applicable. λc: weight of the consistency loss. o: relative change from b predicted by the model. MSE: mean squared error.',
    ),
    'Table2': (
        'Preintervention characteristics of the analyzed participants, overall and by observed response type.',
        'Means over valid preintervention days. Short check: screen session <10 seconds. Response types are defined in Section 2.4. P: Kruskal-Wallis test across the 3 response types.',
    ),
    'Table3': (
        'Change in daily smartphone use from the preintervention period (79 participants).',
        'Reduction: preintervention mean minus period mean (positive = less use). dz: Cohen dz. LMM: linear mixed-effects model.',
    ),
    'Table4': (
        'Out-of-sample predictive performance in participant-level 5-fold cross-validation (1439 samples, 79 participants).',
        'Bold indicates the best value in each comparison (lowest MSE and MAPE, highest R²) when it belongs to the response curve model. Values are estimates (95% CI, participant-level bootstrap). Metrics were calculated for each training run and then averaged. Baseline cells are merged across backbones because baselines do not depend on the backbone. MSE: mean squared error; CI: confidence interval; MAPE: mean absolute percentage error; LSTM: long short-term memory; GRU: gated recurrent unit; TCN: temporal convolutional network.',
    ),
    'Table5': (
        'Ablation of the response curve module: models without the module compared with the response curve model.',
        'Bold: primary comparison. Values are the change in MSE of the response curve model relative to the comparator (negative: lower error), with the percentage change in parentheses. Participant-level Diebold-Mariano test (1-sample t test on 79 participant means): *P<.05, **P<.01, ***P<.001. t statistics, HAC tests, and tests against the simple baselines are in Table S8.',
    ),
    'Table6': (
        'Individual response parameters by observed response type.',
        "Median (IQR) of out-of-sample estimates from the GRU response curve model (Equation 3). s: initial response size (proportional reduction from the preintervention mean on the first intervention day, day 0). k: recovery rate (1/day); half-life = ln 2/k. Day 6/last origin: forecast origin on intervention day 6 / each participant's last origin. η²H: effect size based on the Kruskal-Wallis H statistic (Section 2.7). Pairwise P: Mann-Whitney tests with Holm correction. IQR: interquartile range.",
    ),
    'TableS1': (
        'TRIPOD+AI checklist and location in the manuscript.',
        'Items abbreviated from TRIPOD+AI. Locations refer to sections of the main text.',
    ),
    'TableS2': (
        'Recruitment, data collection, and intervention procedures.',
        'h: hours. Usual daily use: daily smartphone use reported in the application form and verified against Digital Wellbeing weekly reports.',
    ),
    'TableS3': (
        'Hourly input features (8 per hour; time of day encoded by 2 features).',
        'Features were standardized with training-participant statistics in each fold; missing hourly slots were set to 0 after standardization.',
    ),
    'TableS4': (
        'Data quality checks of the smartphone usage logs (79 participants).',
        'ICC: intraclass correlation coefficient; MAD: median absolute deviation; FDR: false discovery rate; OR: odds ratio; SD: standard deviation; CI: confidence interval.',
    ),
    'TableS5': (
        'Model architecture and training settings used for all models and backbones.',
        'GRU: gated recurrent unit; LSTM: long short-term memory; MLP: multilayer perceptron; ReLU: rectified linear unit; TCN: temporal convolutional network.',
    ),
    'TableS6': (
        'Parameter estimates with and without the consistency loss (hold-out test set, 19 participants, day 6 origin).',
        'Preliminary hold-out analysis (60 training and 19 test participants). The proposed model was checked with the LSTM backbone as a representative; the main parameter analysis (Table 6 of the main text) uses the GRU response curve model with the same losses. ρ: Spearman rank correlation.',
    ),
    'TableS7': (
        'Sensitivity of the response type definition to its thresholds.',
        'Bold: main definition. —: not tested (tests were run for early thresholds of 5%-15%). Early threshold: minimum days 0-6 reduction for a responder; retention ratio: minimum ratio of days 14-20 to days 0-6 reduction for a sustained responder. P: Kruskal-Wallis test. η²H: effect size based on the Kruskal-Wallis H statistic, (H − g + 1)/(n − g), where g is the number of groups and n the number of participants (Section 2.7 of the main text); negative values indicate no effect.',
    ),
    'TableS8': (
        'Full Diebold-Mariano test results of the response curve model against each comparator.',
        'd: squared error of the comparator minus that of the response curve model (d>0 favors the response curve model). Primary test: participant-level t test. HAC: heteroskedasticity and autocorrelation consistent Diebold-Mariano test.',
    ),
    'TableS9': (
        'Mean squared error (min²) by observed response type.',
        'MSE was calculated for each training run and averaged, as in Table 4. Weighted-average forecast: see Appendix G.3. Bold: lower than both baselines without training. Fading: fading responder; Sustained: sustained responder.',
    ),
    'TableS10': (
        'Absolute relative differences from preintervention mean daily use b and comparison with a weighted-average forecast.',
        'Absolute relative difference from b = |prediction − b|/b. Weighted-average forecast: b + α × (last-3-day mean − b), with α estimated by least squares on the training participants of each fold. MSE difference: MSE of the model minus that of the weighted-average forecast (negative: lower error), with the percentage change in parentheses. P: participant-level Diebold-Mariano test (1-sample t test on 79 participant means).',
    ),
    'TableS11': (
        'Sensitivity to input length (GRU, forecast horizon 3 days).',
        'Performance metrics are means (SDs) across training runs. SD: standard deviation. P: participant-level Diebold-Mariano test against the 7-day input. MAPE: mean absolute percentage error; MSE: mean squared error.',
    ),
    'TableS12': (
        'Sensitivity to forecast horizon (GRU, input 7 days).',
        'All horizons are evaluated on the same forecast origins (intervention days −1 to 13), whose target day lies within the intervention at every horizon. Performance metrics are means (SDs) across training runs. SD: standard deviation. MAPE: mean absolute percentage error; MSE: mean squared error.',
    ),
    'TableS13': (
        'Sensitivity to training settings (GRU, input 7 days, forecast horizon 3 days).',
        'One setting changed at a time from the main setting; hidden size: sequence/day encoder; λc: weight of the consistency loss in Equation 4 of the main text. Performance metrics are means (SDs) across training runs. SD: standard deviation. P: participant-level Diebold-Mariano test against the main setting. MAPE: mean absolute percentage error; MSE: mean squared error.',
    ),
}

# Tables whose content does not come from the analysis outputs (design, checklist, and settings).
STATIC = {
    'Table1': [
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
            'Predicts a free relative change o from b: prediction = b × (1 + o); squared error relative to b',
        ],
        [
            'Response curve model (proposed)',
            '✓',
            '✓',
            '✓',
            '✓',
            'Outputs s and k: prediction = b × [1 − s × exp(−k × t)] (Equation 3); loss of Equation 4 with λc = 1',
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
            'Prediction = b, which assumes no change from the preintervention level; no training',
        ],
    ],
    'TableS1': [
        ['Item', 'Section', 'Checklist content (abbreviated)', 'Location'],
        [
            '1',
            'Title',
            'Identify the study as developing or evaluating a prediction model, the target population, and the outcome',
            'Title',
        ],
        ['2', 'Abstract', 'See TRIPOD+AI for Abstracts', 'Abstract'],
        [
            '3a-3c',
            'Introduction',
            'Health care context, rationale, target population and intended use, known inequalities',
            'Sections 1.1-1.4',
        ],
        ['4', 'Objectives', 'Specify development and/or evaluation', 'Section 1.5; Section 2.1'],
        [
            '5a, 5b',
            'Data',
            'Data sources and their representativeness; dates of data collection',
            'Section 2.2; Appendix B (Table S2)',
        ],
        [
            '6a-6c',
            'Participants',
            'Setting; eligibility criteria; treatments (intervention) received',
            'Section 2.2; Appendix B (Table S2)',
        ],
        ['7', 'Data preparation', 'Preprocessing and data quality checks', 'Section 2.3; Appendix C'],
        [
            '8a-8c',
            'Outcome',
            'Definition and timing of the predicted outcome; assessor and blinding',
            'Section 2.3.3 (outcome is device-logged, no assessor)',
        ],
        ['9a-9c', 'Predictors', 'Choice and definition of predictors', 'Section 2.3.1; Table S3'],
        ['10', 'Sample size', 'How the study size was arrived at', 'Sections 2.2 and 2.6.1; Section 4.6'],
        ['11', 'Missing data', 'Handling of missing data', 'Section 2.3.1; Appendix C'],
        ['12a', 'Analytical methods', 'Data use and partitioning', 'Section 2.6.1; Figure 4'],
        [
            '12b',
            'Analytical methods',
            'Handling of predictors (scaling, transformation)',
            'Sections 2.3.1-2.3.2',
        ],
        [
            '12c',
            'Analytical methods',
            'Model type, rationale, building steps, hyperparameters, internal validation',
            'Sections 2.5 and 2.6.1 (Figure 3); Appendix D (Table S5)',
        ],
        [
            '12d',
            'Analytical methods',
            'Heterogeneity across clusters',
            'Section 2.6.3 (participant-level tests); Sections 3.3.1-3.3.2',
        ],
        ['12e', 'Analytical methods', 'Performance measures and model comparison', 'Section 2.6.3'],
        [
            '12f, 12g',
            'Analytical methods',
            'Model updating; calculation of predictions for evaluation',
            'Not applicable (no updating); Section 2.6.1',
        ],
        ['13', 'Class imbalance', 'Methods for class imbalance', 'Not applicable (continuous outcome)'],
        [
            '14',
            'Fairness',
            'Approaches to model fairness',
            'Not assessed across sociodemographic groups; performance heterogeneity by observed response type in Section 3.3.1',
        ],
        ['15', 'Model output', 'Output and any thresholds', 'Sections 2.3.3 and 2.5 (minutes per day; s, k)'],
        [
            '16',
            'Training vs evaluation',
            'Differences between development and evaluation data',
            'Section 2.6.1 (same population, participant-level split)',
        ],
        ['17', 'Ethical approval', 'Ethics committee and consent', 'Section 2.8'],
        [
            '18a-18d',
            'Open science',
            'Funding; conflicts; protocol; registration',
            'Funding; Conflicts of Interest; protocol and registration: [not registered / registration number]',
        ],
        ['18e, 18f', 'Open science', 'Data and code availability', 'Data Availability'],
        [
            '19',
            'Patient and public involvement',
            'Involvement statement',
            '[Patient and public involvement statement]',
        ],
        [
            '20a-20c',
            'Participants (results)',
            'Flow, characteristics, development vs evaluation comparison',
            'Figure 2; Table 2; Sections 2.2 and 3.1',
        ],
        [
            '21',
            'Model development',
            'Numbers of participants and outcomes in each analysis',
            'Sections 3.1 and 3.3; table notes',
        ],
        [
            '22',
            'Model specification',
            'Full model or code',
            'Section 2.5; Table S5; code availability (Data Availability)',
        ],
        [
            '23a, 23b',
            'Model performance',
            'Performance with CIs, including subgroups and clusters',
            'Tables 4-5; Tables S8, S9, and S10; Figure 6',
        ],
        ['24', 'Model updating', 'Results of model updating', 'Not applicable'],
        ['25-27c', 'Discussion', 'Interpretation, limitations, usability, next steps', 'Sections 4.1-4.7'],
    ],
    'TableS2': [
        ['Item', 'Description'],
        [
            'Recruitment',
            'Posters on university bulletin boards, social media advertisements (Instagram, Facebook), and notices on a university student online community and other online boards; several enrollment rounds',
        ],
        [
            'Inclusion criteria',
            'Adults aged 19-55 years who used an Android smartphone for ≥3 h per day on average and were willing to reduce their use',
        ],
        [
            'Exclusion criteria',
            'No consent; current treatment for a psychiatric disorder (application form); use of ≥2 smartphones; use of a digital well-being app in the previous 8 weeks; planned travel abroad during the study',
        ],
        ['Participant flow', '80 enrolled; 1 excluded for a device logging failure; 79 analyzed'],
        [
            'Usual daily use',
            'Self-reported band (<3, 3-5, 5-7, 7-10, ≥10 h) verified against Digital Wellbeing weekly reports of the previous 2 weeks',
        ],
        [
            'Logging app',
            'Android app developed by the research team; foreground app events (UsageStatsManager), screen on and off events, and notification delivery logged continuously and uploaded to the research server; background audio or video not counted',
        ],
        [
            'Data collection period',
            'September 19 to December 5, 2026; intervention start dates spread over 23 dates (October 3 to November 15, 2026)',
        ],
        [
            'Study schedule',
            'Days 1-14: preintervention (no intervention); days 15-35: intervention (21 days). First 35 days of a 16-week study; the same procedure for all participants up to day 35',
        ],
        [
            'Intervention windows',
            'Nine 2-hour windows from 8 AM to 2 AM the next day, on every intervention day; no windows or notifications from 2 AM to 8 AM (assumed sleep time with little use)',
        ],
        [
            'Notifications',
            'At the start of each window (usage target for the window) and when use in the window reached 50% and 90% of the target',
        ],
        [
            'Usage target per window',
            'By usual daily use: 3-5 h, 20 min; 5-7 h, 30 min; 7-10 h, 40 min; ≥10 h, 50 min. Applied to total screen-on time, not to specific apps',
        ],
    ],
    'TableS3': [
        ['Feature', 'Definition', 'Unit'],
        ['Use time', 'Minutes the screen was on within the hour (screen-on to screen-off)', 'min'],
        ['Sessions', 'Screen sessions started within the hour', 'count'],
        ['Short checks', 'Sessions shorter than 10 seconds', 'count'],
        ['Hedonic use', 'Foreground time of social networking, video, content, and game apps', 'min'],
        ['Time of day (sine, cosine)', 'sin(2πj/24), cos(2πj/24) for hour of day j (0-23)', '—'],
        ['Weekend', '1 on Saturday or Sunday', 'binary'],
        ['Intervention', '1 on intervention days (t ≥ 0)', 'binary'],
    ],
    'TableS4': [
        ['Check', 'Criterion', 'Result'],
        [
            'Completeness',
            'Valid day: ≥90% of hourly slots captured',
            '96.2% of person-days valid; 43 participants complete for 35 days; 5 participants >20% missing days; longest run of missing days 4',
        ],
        [
            'Plausibility',
            'Impossible values (>60 min/hour, >1440 min/day, negative values, short checks > sessions)',
            '0 occurrences',
        ],
        [
            'Reproducibility',
            'Daily use recomputed from raw logs vs preprocessed values',
            '2660 valid days; maximum difference 0.0005 min',
        ],
        ['Outliers', 'Within-person robust z (median/MAD) >3.5', '15 days (0.56%), retained and listed'],
        [
            'Test-retest reliability',
            'ICC(2,1) between preintervention weeks 1 and 2',
            'Daily use 0.90 (95% CI 0.86-0.94); sessions, short checks, hedonic use 0.86-0.93',
        ],
        [
            'Reliability of b',
            'Single-day ICC and Spearman-Brown for a 14-day mean',
            'Single day 0.61; 14-day mean 0.96; 7-day mean 0.92',
        ],
        [
            'Preintervention stability',
            'Linear trend over the 14 preintervention days',
            '1.21 min/day (95% CI −1.19 to 3.61), P=.32; no participant with a significant trend after FDR correction',
        ],
        ['Day-of-week effect', 'Weekend vs weekday, mixed model', '−42.9 min/day on weekends, P<.001'],
        [
            'Missingness mechanism',
            'Logistic mixed model of missing days',
            'Unrelated to period (P=.52); higher with higher preintervention use (OR 1.78 per SD, P=.006)',
        ],
        [
            'Long sessions',
            'Screen sessions >2 hours',
            '21.1% of use time; app switches during sessions (median 20.1/hour) indicate active use; excluding them still yields a significant first-week reduction (−31.7 min, P<.001)',
        ],
    ],
    'TableS5': [
        ['Setting', 'Value', 'Basis', 'Sensitivity analysis'],
        ['Optimizer', 'Adam', 'Standard optimizer for small neural networks', '—'],
        [
            'Learning rate',
            '0.003',
            'Conventional range for Adam (10⁻³ to 10⁻²); fixed, not tuned',
            '0.001, 0.01',
        ],
        ['Weight decay', '0.0001', 'Light regularization; fixed, not tuned', '—'],
        ['Batch size', '64', 'Conventional value', '—'],
        ['Gradient norm clipping', '5', 'Guards against exploding gradients in recurrent encoders', '—'],
        [
            'Epochs',
            '100, no early stopping',
            'No separate validation set with 79 participants (Section 2.6.1)',
            '—',
        ],
        ['Random seeds per fold', '5', 'Averages out initialization variability', '—'],
        ['Day encoder hidden size', '16', 'Small encoder for 24 hourly steps and 79 participants', '8, 32'],
        ['Sequence encoder hidden size', '32', 'Small encoder for 7 day vectors', '16, 64'],
        ['Output MLP', '16 hidden units, ReLU', 'Small head shared by all 3 models', '—'],
        ['Consistency loss weight λc', '1', 'Equal weight to the target loss', '0.3, 3'],
        [
            'Target loss',
            'Standard forecast: squared error of standardized daily use; baseline-informed forecast and response curve model: squared error relative to b (response curve model: plus the consistency loss)',
            'Puts participants with different usage levels on a common scale',
            '—',
        ],
        [
            'Bounds of s and k',
            '0 < s < 1; 0.001 ≤ k ≤ 3 per day',
            'Reduction from b with recovery; faster recovery (half-life < 0.23 days) is not distinguishable in daily data',
            '—',
        ],
        [
            'Input length',
            '7 days',
            'Weekly cycle (5 weekdays and 2 weekend days; Section 2.3.3); reliability checked in Table S4',
            '3, 5, 14 days',
        ],
        [
            'Forecast horizon',
            '3 days',
            'Practical lead time for adapting an intervention (Section 2.3.3)',
            '1, 5, 7 days',
        ],
        ['LSTM, GRU', '1 layer; last hidden state', 'Standard recurrent encoders', '—'],
        [
            'Transformer',
            '4 heads, 2 layers, feed-forward 2 × hidden size, no dropout',
            'Same hidden size as the recurrent encoders',
            '—',
        ],
        [
            'TCN',
            '3 causal dilated convolutional layers (kernel 3, dilations 1, 2, 4) with a residual connection (1×1 convolution from input to output)',
            'Same hidden size as the recurrent encoders',
            '—',
        ],
        [
            'Input standardization',
            'Training participants of each fold only',
            'Prevents information leakage',
            '—',
        ],
        [
            'Trainable parameters (response curve model)',
            'LSTM 8658; GRU 6642; Transformer 23,426; TCN 11,026',
            'Kept small for 79 participants',
            '—',
        ],
        [
            'Software',
            'Python 3.13, PyTorch 2.15.0, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, matplotlib 3.11.2; CPU',
            '—',
            '—',
        ],
    ],
}
