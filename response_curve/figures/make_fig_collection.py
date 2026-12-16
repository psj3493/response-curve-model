"""Draw Multimedia Appendix Figure S1 (data collection and intervention procedure).

Usage: python make_fig_collection.py OUT_DIR
"""

import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8})
DARK = '#222222'
FILL = '#ffffff'
BLUE = '#dbe7f3'

steps = [
    ('Recruitment', 'University posters, social media advertisements, online communities', FILL),
    (
        'Screening and enrollment',
        'Eligibility check; usual daily use band verified with\nDigital Wellbeing weekly reports (2 weeks); online consent',
        FILL,
    ),
    (
        'Logging app installation',
        'Foreground app, screen on/off, and notification events\nlogged continuously and uploaded to the research server',
        FILL,
    ),
    ('Preintervention (days 1–14)', 'Usual use recorded without intervention', FILL),
    (
        'Intervention (days 15–35)',
        'Usage target for each of nine 2-hour windows (8 AM–2 AM);\nnotifications at window start and at 50% and 90% of the target;\ntarget 20–50 min per window by usual daily use',
        BLUE,
    ),
    ('Analysis data', 'First 35 days of the 16-week study (79 participants)', FILL),
]

fig, ax = plt.subplots(figsize=(5.2, 6.0))
W, H, GAP = 4.2, 0.62, 0.34
x0 = 0.4
y = 0
boxes = []
for title, detail, fc in steps:
    h = H + 0.17 * detail.count('\n')
    y -= h
    ax.add_patch(Rectangle((x0, y), W, h, fc=fc, ec=DARK, lw=0.7))
    ax.text(x0 + W / 2, y + h - 0.1, title, ha='center', va='top', fontweight='bold', fontsize=8.5)
    ax.text(x0 + W / 2, y + h - 0.3, detail, ha='center', va='top', fontsize=7.5, linespacing=1.35)
    boxes.append((y, y + h))
    y -= GAP
for (b0, t0), (b1, t1) in zip(boxes[:-1], boxes[1:]):
    ax.add_patch(
        FancyArrowPatch(
            (x0 + W / 2, b0), (x0 + W / 2, t1), arrowstyle='-|>', mutation_scale=8, lw=0.7, color=DARK
        )
    )
# Bracket for the continuous logging period (preintervention and intervention).
top = boxes[3][1]
bot = boxes[4][0]
xb = x0 + W + 0.12
ax.plot([xb, xb + 0.1, xb + 0.1, xb], [top, top, bot, bot], color=DARK, lw=0.7)
ax.text(xb + 0.18, (top + bot) / 2, 'Continuous\nlogging', va='center', ha='left', fontsize=7.5)
ax.set_xlim(0.3, x0 + W + 0.95)
ax.set_ylim(y + GAP - 0.05, 0.05)
ax.axis('off')
fig.savefig(f'{OUT}/FigureS1_data_collection.png', dpi=600, bbox_inches='tight')
fig.savefig(f'{OUT}/FigureS1_data_collection.pdf', bbox_inches='tight')
print('FigureS1_data_collection')
