"""Draw Figure 1 (study overview: the 6 stages and the Methods section of each).

Usage: python make_fig_architecture.py OUT_DIR
"""

import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stix'})
K, G, ACC = '#000000', '#595959', '#dbe8f5'
LW = 0.9
fig = plt.figure(figsize=(7.5, 3.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis('off')


def rect(x, y, w, h, fc='white', ls='-', ec=K):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=LW, ls=ls))


def lines(x, items, fs=8.1, lh=2.32):
    ytop = YM + (len(items) - 1) * lh / 2 + 1.2
    for i, s in enumerate(items):
        ax.text(x, ytop - i * lh, s, ha='center', va='top', fontsize=fs)


def arrow(x0, y0, x1, y1):
    ax.annotate(
        '',
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle='-|>', color=K, lw=LW, mutation_scale=8, shrinkA=0, shrinkB=0),
    )


def title(x, s):
    ax.text(x, 40.3, s, ha='center', va='center', fontsize=9.5, fontweight='bold', linespacing=1.15)


Y0, Y1 = 1.0, 36.5
YM = (Y0 + Y1) / 2 + 0.8
GAP = 1.6
widths = [14.8, 14.2, 15.2, 16.4, 15.6, 14.6]
cols, x = [], 0.4
for w in widths:
    cols.append((x, w))
    x += w + GAP
stages = [
    (
        'Data\ncollection',
        'Section 2.2',
        {},
        [
            'Adults with passive',
            'smartphone usage',
            'logging',
            '(79 analyzed)',
            '',
            '14 preintervention',
            '+ 21 intervention',
            'days (daily',
            'notifications)',
        ],
    ),
    (
        'Preprocessing',
        'Section 2.3',
        {},
        [
            'Hourly usage',
            'features',
            '',
            'Usual use level',
            '(preintervention',
            'mean)',
            '',
            'Samples: last',
            '7 days → daily',
            'use 3 days ahead',
        ],
    ),
    (
        'Observed response\nanalysis',
        'Section 2.4',
        {},
        [
            'Participant',
            'characteristics',
            '',
            'Pre-post change',
            '(paired tests,',
            'mixed model)',
            '',
            'Observed',
            'response types',
            '(nonresponder,',
            'fading, sustained)',
        ],
    ),
    (
        'Response curve\nprediction model',
        'Section 2.5',
        {'fc': ACC},
        [
            'Personal response',
            'curve from recent',
            'usage history',
            '',
            'Initial response size',
            'and recovery rate',
            'per participant',
            '',
            'Forecast of',
            'daily use',
            '',
            '(see Figure 3)',
        ],
    ),
    (
        'Evaluation',
        'Section 2.6',
        {},
        [
            'Participant-level',
            '5-fold cross-',
            'validation',
            '',
            'Comparators:',
            'free-form forecasts,',
            'simple baselines',
            '',
            'MSE, MAPE, R²',
            'Diebold-Mariano',
            'tests',
        ],
    ),
    (
        'Interpretation',
        'Section 2.7',
        {'ls': (0, (3, 2))},
        [
            'Response size',
            'and recovery',
            'by response type',
            '',
            'Potential use:',
            'early detection',
            'of nonresponders;',
            'adaptive timing',
            'of intervention',
        ],
    ),
]
for (x, w), (t, sec, kw, items) in zip(cols, stages):
    title(x + w / 2, t)
    rect(x, Y0, w, Y1 - Y0, **kw)
    lines(x + w / 2, items)
    ax.text(x + w / 2, Y0 + 1.6, sec, ha='center', va='center', fontsize=7.6, color=G, style='italic')
for (xa, wa), (xb, _) in zip(cols[:-1], cols[1:]):
    arrow(xa + wa, YM, xb, YM)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(f'{OUT}/Figure1_overview.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.03)
print('Figure1_overview')
