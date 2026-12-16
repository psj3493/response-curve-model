"""Draw Figure 3 (structure of the response curve model in three stages).

Usage: python make_fig_model_plain.py OUT_DIR
"""

import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stix'})
K, G, LG, ACC = '#000000', '#6b6b6b', '#b5b5b5', '#dbe8f5'
LW = 0.9
FS = 1.13  # Text scale of the published figure.
fig = plt.figure(figsize=(7.5, 4.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 57.3)
ax.axis('off')


def rect(x, y, w, h, fc='white', ls='-', ec=K, lw=LW):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls))


def t(x, y, s, fs=8, ha='center', va='center', color=K, style='normal', rot=0, weight='normal'):
    ax.text(
        x, y, s, ha=ha, va=va, fontsize=fs * FS, color=color, style=style, rotation=rot, fontweight=weight
    )


def box(x, y, w, h, title, sub=None, fc='white', ls='-', fs=7.5, sfs=6.1):
    rect(x, y, w, h, fc=fc, ls=ls)
    if sub is None:
        t(x + w / 2, y + h / 2, title, fs=fs)
    else:
        t(x + w / 2, y + h * 0.68, title, fs=fs)
        t(x + w / 2, y + h * 0.30, sub, fs=sfs)


def arrow(x0, y0, x1, y1, color=K, ls='-'):
    ax.annotate(
        '',
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle='-|>', color=color, lw=LW, ls=ls, mutation_scale=7.5, shrinkA=0, shrinkB=0
        ),
    )


def line(xs, ys, color=K, ls='-', lw=LW):
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, solid_capstyle='butt')


# Stage panels.
PY0, PY1 = 1.5, 56.0
for x0, x1, title in [
    (0.8, 25.2, 'Stage 1. Input'),
    (27.6, 62.2, 'Stage 2. Estimating personal response'),
    (64.6, 99.2, 'Stage 3. Response curve and forecast'),
]:
    rect(x0, PY0, x1 - x0, PY1 - PY0, fc='none', ec=G, lw=0.7)
    t((x0 + x1) / 2, PY1 - 2.6, title, fs=7.6, weight='bold')

# Stage 1.
for j in range(7):
    rect(3.0 + j * 0.85, 31.0 + j * 0.85, 12.5, 11.0, fc='white', lw=0.7)
x0, y0 = 3.0 + 6 * 0.85, 31.0 + 6 * 0.85
for r in range(1, 4):
    line([x0, x0 + 12.5], [y0 + r * 11 / 4] * 2, color=LG, lw=0.5)
for c in range(1, 8):
    line([x0 + c * 12.5 / 8] * 2, [y0, y0 + 11], color=LG, lw=0.5)
t(x0 + 6.25, y0 + 11 + 1.3, '24 hours', fs=6.8)
t(1.9, 36.5, r'$L$ days', fs=7.0, rot=90)
t(13.0, 27.6, 'Hourly smartphone use', fs=7.6)
t(13.0, 24.6, r'past $L$ days, 8 features per hour', fs=6.5)
t(13.0, 22.2, '(use time, sessions, short checks, ...)', fs=6.5)
box(2.8, 5.5, 20.4, 12.0, 'Fixed inputs', None)
ax.texts[-1].set_position((13.0, 15.0))
t(13.0, 11.3, r'Usual use level ($b$)', fs=6.8)
t(13.0, 8.3, 'Current intervention day', fs=6.8)

# Stage 2.
BX, BW = 32.3, 29.2
box(BX, 41.5, BW, 8.5, 'Day encoder', 'summarizes the hourly pattern of each day')
box(BX, 29.5, BW, 8.5, 'Sequence encoder', r'summarizes how use changed over the $L$ days')
line([31.3, 30.5, 30.5, 31.3], [50.0, 50.0, 29.5, 29.5], color=G, lw=0.7)
t(29.0, 39.75, 'Time-series\nencoder', fs=6.4, rot=90)
box(BX, 17.5, BW, 8.5, 'Parameter head', 'combines the summary with the fixed inputs')
box(BX, 4.5, 13.9, 9.0, r'Initial response size ($s$)', 'fraction, 0 to 1', fc=ACC, fs=5.9, sfs=5.9)
box(BX + 15.3, 4.5, 13.9, 9.0, r'Recovery rate ($k$)', 'return rate per day', fc=ACC, fs=5.9, sfs=5.9)
arrow(x0 + 12.5, 45.75, BX, 45.75)
arrow(BX + BW / 2, 41.5, BX + BW / 2, 38.0)
arrow(BX + BW / 2, 29.5, BX + BW / 2, 26.0)
arrow(BX + 9.0, 17.5, BX + 7.0, 13.5)
arrow(BX + BW - 9.0, 17.5, BX + BW - 7.0, 13.5)
line([23.2, 26.4, 26.4], [11.5, 11.5, 21.75])
arrow(26.4, 21.75, BX, 21.75)

# Stage 3.
CX, CW = 67.5, 29.0
box(CX, 42.0, CW, 8.5, 'Personal response curve', r'$\mathrm{use}=b\,(1-s\,e^{-kt})$', fc=ACC, sfs=8.0)
line([BX + 6.95, BX + 6.95], [4.5, 3.0])
line([BX + 22.25, BX + 22.25], [4.5, 3.0])
line([BX + 6.95, 63.4, 63.4], [3.0, 3.0, 46.25])
arrow(63.4, 46.25, CX, 46.25)
t(65.8, 47.7, r'$s,k$', fs=7.6)
# Mini plot.
px0, py0, pw, ph = 71.0, 18.0, 24.0, 18.5
line([px0, px0 + pw], [py0, py0], lw=0.7)
line([px0, px0], [py0, py0 + ph], lw=0.7)
tmax = 12.0
s_, k_ = 0.36, 0.17
X = lambda tt: px0 + tt / tmax * pw
Y = lambda v: py0 + ph * (v - 0.45) / 0.6
tt = np.linspace(0, tmax, 120)
line([px0, px0 + pw], [Y(1.0)] * 2, color=G, ls=(0, (2.5, 1.8)), lw=0.7)
t(px0 + pw + 0.4, Y(1.0), r'$b$', fs=8.6, ha='left')
ax.plot(X(tt), Y(1 - s_ * np.exp(-k_ * tt)), color=K, lw=1.2)
tau, tgt = 6, 9
rng = np.random.default_rng(4)
for d in range(0, tau + 1):
    c = 1 - s_ * np.exp(-k_ * d)
    o = c + rng.normal(0, 0.035)
    line([X(d)] * 2, [Y(c), Y(o)], color=G, ls=(0, (1, 1)), lw=0.6)
    ax.plot(X(d), Y(o), 'o', ms=2.6, color=G, mec='none')
line([X(tau)] * 2, [py0, py0 + ph * 0.93], color=G, ls=(0, (3, 1.5, 1, 1.5)), lw=0.6)
ct = 1 - s_ * np.exp(-k_ * tgt)
ot = ct - 0.07
ax.plot(X(tgt), Y(ct), 'o', ms=3.8, mfc='white', mec=K, mew=0.9)
ax.plot(X(tgt), Y(ot), 's', ms=3.0, color=K, mec='none')
line([X(tgt)] * 2, [Y(ot), Y(ct)], color=K, ls=(0, (1, 1)), lw=0.7)
t(X(tau), py0 - 1.4, 'today', fs=6.8)
t(X(tgt), py0 - 1.4, r'today + $h$', fs=6.8)
t(px0 + pw / 2, py0 - 3.7, 'Intervention day', fs=7.0)
t(px0 - 1.3, py0 + ph / 2, 'Daily use (min)', fs=6.8, rot=90)
t(X(0.3), Y(0.86), 'observed days', fs=6.1, ha='left')
t(X(tgt) + 0.8, Y(ct) - 0.7, 'forecast', fs=6.6, ha='left')
t(X(tgt) + 0.7, Y(ot) - 1.0, 'actual', fs=6.6, ha='left')
arrow(CX + CW / 2, 42.0, CX + CW / 2, py0 + ph + 0.6)
box(
    CX,
    4.5,
    CW,
    8.0,
    'Training only',
    'curve must fit the forecast day\nand the days already observed',
    ls=(0, (3, 2)),
    sfs=7.4,
)
arrow(CX + CW - 2.0, py0 - 1.0, CX + CW - 2.0, 12.5, color=G, ls=(0, (3, 2)))
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(f'{OUT}/Figure3_model.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.03)
print('Figure3_model')
