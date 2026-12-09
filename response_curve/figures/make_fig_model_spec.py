"""Figure S2 (Multimedia Appendix 1, Appendix E): detailed structure of the response curve model in three stages, with symbols and equation numbers (black lines, one accent color, no backbone names).
Stage 1 input representation (Eqs. 1-2), Stage 2 hierarchical encoder and parameter head (Eqs. 3-7),
Stage 3 response curve and training loss (Eqs. 8-13).  usage: python make_fig_model.py OUT_DIR"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "stix"})
K, G, LG, ACC = "#000000", "#6b6b6b", "#b5b5b5", "#dbe8f5"
LW = 0.9
fig = plt.figure(figsize=(7.5, 4.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 57.3); ax.axis("off")

def rect(x, y, w, h, fc="white", ls="-", ec=K, lw=LW):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls))
def t(x, y, s, fs=8, ha="center", va="center", color=K, style="normal", rot=0, weight="normal"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, style=style, rotation=rot, fontweight=weight)
def box(x, y, w, h, title, sub=None, fc="white", ls="-", fs=7.5, sfs=6.7):
    rect(x, y, w, h, fc=fc, ls=ls)
    if sub is None: t(x + w / 2, y + h / 2, title, fs=fs)
    else: t(x + w / 2, y + h * 0.68, title, fs=fs); t(x + w / 2, y + h * 0.30, sub, fs=sfs)
def arrow(x0, y0, x1, y1, color=K, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=LW, ls=ls, mutation_scale=7.5, shrinkA=0, shrinkB=0))
def line(xs, ys, color=K, ls="-", lw=LW):
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, solid_capstyle="butt")

# ---- stage panels ----
PY0, PY1 = 1.5, 56.0
for x0, x1, title in [(0.8, 25.2, "Stage 1. Input representation"),
                      (27.6, 62.2, "Stage 2. Hierarchical encoder and parameter head"),
                      (64.6, 99.2, "Stage 3. Response curve and training loss")]:
    rect(x0, PY0, x1 - x0, PY1 - PY0, fc="none", ec=G, lw=0.7)
    t((x0 + x1) / 2, PY1 - 2.6, title, fs=7.6, weight="bold")

# ---- Stage 1 ----
for j in range(7):
    rect(3.0 + j * 0.85, 31.0 + j * 0.85, 12.5, 11.0, fc="white", lw=0.7)
x0, y0 = 3.0 + 6 * 0.85, 31.0 + 6 * 0.85
for r in range(1, 4): line([x0, x0 + 12.5], [y0 + r * 11 / 4] * 2, color=LG, lw=0.5)
for c in range(1, 8): line([x0 + c * 12.5 / 8] * 2, [y0, y0 + 11], color=LG, lw=0.5)
t(x0 + 6.25, y0 + 11 + 1.3, "24 hourly bins", fs=6.8, color=G)
t(1.9, 36.5, "7 days", fs=6.8, color=G, rot=90)
t(13.0, 27.6, r"$\mathbf{X}_{i,\tau}\in\mathbb{R}^{7\times24\times8}$", fs=9)
t(13.0, 24.6, "hourly usage features, last 7 days", fs=6.5, color=G)
t(13.0, 22.2, "(usage, sessions, short checks, ...)", fs=6.5, color=G)
box(2.8, 5.5, 20.4, 12.0, "Static inputs", None)
ax.texts[-1].set_position((13.0, 15.0))
t(13.0, 11.3, r"$b_i$: preintervention mean (Eq. 1)", fs=6.8)
t(13.0, 8.3, r"$\tau$: reference day", fs=6.8)

# ---- Stage 2 ----
BX, BW = 32.5, 27.5
box(BX, 41.5, BW, 8.5, r"Day encoder $f_{\mathrm{day}}$ (Eqs. S11–S12)", r"24 hourly bins $\rightarrow$ $\mathbf{u}_{i,d}\in\mathbb{R}^{16}$, shared across days")
box(BX, 29.5, BW, 8.5, r"Sequence encoder $f_{\mathrm{seq}}$ (Eq. S13)", r"$\mathbf{u}_{i,\tau-6},\ldots,\mathbf{u}_{i,\tau}$ $\rightarrow$ $\mathbf{h}_{i,\tau}\in\mathbb{R}^{32}$")
line([31.0, 30.2, 30.2, 31.0], [50.0, 50.0, 29.5, 29.5], color=G, lw=0.7)
t(29.2, 35.5, "Time-series\nencoder", fs=6.4, color=G, rot=90)
box(BX, 17.5, BW, 8.5, "Parameter head (Eq. S14)", r"$[\mathbf{h}_{i,\tau};\ \ln(b_i/300);\ \tau/7]$ $\rightarrow$ MLP $\rightarrow$ $(o_1,o_2)$")
box(BX, 4.5, 13.0, 9.0, r"Initial drop $s_i$", r"$\sigma(o_1)\in(0,1)$", fc=ACC)
box(BX + 14.5, 4.5, 13.0, 9.0, r"Recovery rate $k_i$", r"softplus$(o_2)+10^{-3}\leq3$", fc=ACC, sfs=6.4)
t(BX + BW / 2, 15.0, "Eq. S15", fs=6.8, color=G, ha="left")
arrow(x0 + 12.5, 45.75, BX, 45.75)
arrow(BX + BW / 2, 41.5, BX + BW / 2, 38.0)
arrow(BX + BW / 2, 29.5, BX + BW / 2, 26.0)
arrow(BX + 9.0, 17.5, BX + 6.5, 13.5); arrow(BX + BW - 9.0, 17.5, BX + BW - 6.5, 13.5)
line([23.2, 26.4, 26.4], [11.5, 11.5, 21.75]); arrow(26.4, 21.75, BX, 21.75)

# ---- Stage 3 ----
CX, CW = 67.5, 29.0
box(CX, 42.0, CW, 8.5, "Response curve (Eqs. 2, S16)", r"$\hat{y}_i(t)=b_i\,(1-s_i\,e^{-k_i t}),\ \ t\geq0$", fc=ACC, sfs=8.0)
line([BX + BW, 63.4, 63.4], [9.0, 9.0, 46.25]); arrow(63.4, 46.25, CX, 46.25)
t(65.7, 47.9, r"$s_i,k_i$", fs=6.9)
# mini plot
px0, py0, pw, ph = 71.0, 18.0, 24.0, 18.5
line([px0, px0 + pw], [py0, py0], lw=0.7); line([px0, px0], [py0, py0 + ph], lw=0.7)
tmax = 12.0; s_, k_ = 0.36, 0.17
X = lambda tt: px0 + tt / tmax * pw
Y = lambda v: py0 + ph * (v - 0.45) / 0.6
tt = np.linspace(0, tmax, 120)
line([px0, px0 + pw], [Y(1.0)] * 2, color=G, ls=(0, (2.5, 1.8)), lw=0.7)
t(px0 + pw + 0.4, Y(1.0), r"$b_i$", fs=8, ha="left")
ax.plot(X(tt), Y(1 - s_ * np.exp(-k_ * tt)), color=K, lw=1.2)
tau, tgt = 6, 9
rng = np.random.default_rng(4)
for d in range(0, tau + 1):
    c = 1 - s_ * np.exp(-k_ * d); o = c + rng.normal(0, 0.035)
    line([X(d)] * 2, [Y(c), Y(o)], color=G, ls=(0, (1, 1)), lw=0.6)
    ax.plot(X(d), Y(o), "o", ms=2.6, color=G, mec="none")
line([X(tau)] * 2, [py0, py0 + ph * 0.93], color=G, ls=(0, (3, 1.5, 1, 1.5)), lw=0.6)
ct = 1 - s_ * np.exp(-k_ * tgt); ot = ct - 0.07
ax.plot(X(tgt), Y(ct), "o", ms=3.8, mfc="white", mec=K, mew=0.9)
ax.plot(X(tgt), Y(ot), "s", ms=3.0, color=K, mec="none")
line([X(tgt)] * 2, [Y(ot), Y(ct)], color=K, ls=(0, (1, 1)), lw=0.7)
t(X(tau), py0 - 1.4, r"$\tau$", fs=8); t(X(tgt), py0 - 1.4, r"$\tau+3$", fs=8)
t(px0 + pw / 2, py0 - 3.7, r"Intervention day $t$", fs=7.0, color=G)
t(px0 - 1.3, py0 + ph / 2, "Daily use (min)", fs=6.8, color=G, rot=90)
t(X(1.3), Y(0.86), r"$\mathcal{L}_{\mathrm{cons}}$", fs=8, ha="left")
t(X(tgt) + 0.7, Y(ot) - 0.2, r"$\mathcal{L}_{\mathrm{target}}$", fs=8, ha="left")
arrow(CX + CW / 2, 42.0, CX + CW / 2, py0 + ph + 0.6)
box(CX, 4.5, CW, 8.0, "Training loss (Eqs. 4, S17–S18)", r"$\mathcal{L}=\mathcal{L}_{\mathrm{target}}+\lambda_c\,\mathcal{L}_{\mathrm{cons}}$, training only", ls=(0, (3, 2)), sfs=7.4)
arrow(CX + CW - 2.0, py0 - 1.0, CX + CW - 2.0, 12.5, color=G, ls=(0, (3, 2)))
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{OUT}/FigureS2_model_spec.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.03)
print("saved")
