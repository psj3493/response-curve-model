"""Draw Figure 1, the study overview.

Usage: python make_fig_architecture.py OUT
"""

import sys

import matplotlib
import numpy as np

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


def lines(x, ytop, items, fs=7.4, lh=2.45, ha='center'):
    ytop = YM + (len(items) - 1) * lh / 2 + 1.0
    for i, s in enumerate(items):
        ax.text(x, ytop - i * lh, s, ha=ha, va='top', fontsize=fs)


def arrow(x0, y0, x1, y1, ls='-'):
    ax.annotate(
        '',
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle='-|>', color=K, lw=LW, ls=ls, mutation_scale=8, shrinkA=0, shrinkB=0),
    )


def title(x, s):
    ax.text(x, 41.2, s, ha='center', va='center', fontsize=8.4, fontweight='bold')


Y0, Y1 = 4.0, 38.0
YM = (Y0 + Y1) / 2
cols = [(0.5, 17.0), (20.5, 17.0), (41.0, 22.0), (66.5, 16.0), (86.0, 13.5)]
# 1. Data collection.
x, w = cols[0]
title(x + w / 2, 'Data collection')
rect(x, Y0, w, Y1 - Y0)
lines(
    x + w / 2,
    Y1 - 3.0,
    [
        'Adults with passive',
        'smartphone usage',
        'logging (79 analyzed)',
        '',
        '14 preintervention days',
        '+ 21 intervention days',
        '(daily notifications)',
    ],
)
# 2. Preprocessing
x, w = cols[1]
title(x + w / 2, 'Preprocessing')
rect(x, Y0, w, Y1 - Y0)
lines(
    x + w / 2,
    Y1 - 3.0,
    [
        'Hourly usage features',
        '',
        'Usual use level',
        '(preintervention mean)',
        '',
        'Samples: last 7 days',
        '→ daily use 3 days ahead',
    ],
)
# 3. Model (accent).
x, w = cols[2]
title(x + w / 2, 'Response curve prediction model')
rect(x, Y0, w, Y1 - Y0, fc=ACC)
lines(
    x + w / 2,
    Y1 - 3.0,
    [
        'Personal response curve',
        'from recent usage history',
        '',
        'Initial drop and',
        'recovery speed',
        'for each participant',
        '',
        'Forecast of daily use',
        '',
        '(see Figure 3)',
    ],
)
# 4. Evaluation
x, w = cols[3]
title(x + w / 2, 'Evaluation')
rect(x, Y0, w, Y1 - Y0)
lines(
    x + w / 2,
    Y1 - 3.0,
    [
        'Participant-level',
        '5-fold cross-validation',
        '',
        'Comparators:',
        'free-form forecasts,',
        'simple baselines',
        '',
        'MSE, MAPE, R²',
        'Diebold-Mariano tests',
    ],
)
# 5. Interpretation and potential use (dashed).
x, w = cols[4]
title(x + w / 2, 'Interpretation')
rect(x, Y0, w, Y1 - Y0, ls=(0, (3, 2)))
lines(
    x + w / 2,
    Y1 - 3.0,
    [
        'Response size',
        'and recovery',
        'by response type',
        '',
        'Potential use:',
        'early detection',
        'of nonresponders;',
        'adaptive timing of',
        'intervention',
    ],
)
# Arrows between columns.
for (xa, wa), (xb, _) in zip(cols[:-1], cols[1:]):
    arrow(xa + wa, YM, xb, YM)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(f'{OUT}/Figure1_overview.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.03)
print('saved')
