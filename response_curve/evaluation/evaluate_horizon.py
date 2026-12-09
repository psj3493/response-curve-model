"""Forecast-horizon sensitivity evaluation (GRU, 7-day input, 5-fold CV).
Horizon 1, 3, 5, 7 days x (baseline-informed forecast = direct, response curve model = dyncons) + baselines
(last-3-day mean, preintervention mean; computed for each horizon's target day). 3 days reuses the main analysis.
The available samples differ by horizon, so metrics are computed on two sets:
  - all   : every sample available at each horizon
  - common: only (person, origin) pairs available at all four horizons (origin -1 to 13)
DM: person-level t test (primary), HAC (lag = horizon - 1, Harvey correction) for reference.
Usage: python evaluate_horizon.py <hor_root> <3-day direct folder> <3-day dyncons folder> <out>
"""
import sys, glob, math, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
hr, d3, c3, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
key = ["participant", "cutoff_t", "seed"]; base = key + ["target_t", "y", "b", "baseline_mean", "last3_mean"]
F = []
def add(f, h):
    d = pd.read_csv(f)
    for m in ("direct", "dyncons"):
        if f"gru_{m}" in d: F.append(d[base + [f"gru_{m}"]].rename(columns={f"gru_{m}": "pred"}).assign(h=h, head=m))
    if "gru_dyncons" in d:
        for r in ("last3_mean", "baseline_mean"): F.append(d[base].assign(pred=d[r], h=h, head=r))
for f in glob.glob(str(hr / "gru_h*_fold*" / "predictions.csv")): add(f, int(Path(f).parent.name.split("_")[1][1:]))
for f in glob.glob(str(d3 / "gru_direct_fold*" / "predictions.csv")) + glob.glob(str(c3 / "gru_dyncons_fold*" / "predictions.csv")): add(f, 3)
A = pd.concat(F, ignore_index=True).dropna(subset=["pred"]).drop_duplicates(["h", "head"] + key)
HS = sorted(A.h.unique()); print(A.groupby(["h", "head"]).size())
pc = ["participant", "cutoff_t"]
common = set.intersection(*[set(map(tuple, A[A.h == h][pc].drop_duplicates().values)) for h in HS])
A["common"] = [t in common for t in map(tuple, A[pc].values)]
A.to_csv(out / "predictions_long.csv", index=False)
def met(g):
    e = g.pred - g.y
    return pd.Series(dict(n=len(g), MSE=(e ** 2).mean(), MAPE=(e.abs() / g.y.abs()).mean() * 100, R2=1 - (e ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()))
def nw(d, lag):
    d = d - d.mean(); n = len(d); v = d @ d / n
    for k in range(1, lag + 1): v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v
SS, DD = [], []
for sub in ("all", "common"):
    Q = A if sub == "all" else A[A.common]
    M = Q.groupby(["h", "head", "seed"]).apply(met, include_groups=False).reset_index()
    S = M.groupby(["h", "head"])[["n", "MSE", "MAPE", "R2"]].agg(["mean", "std"]); S.columns = [f"{a}_{b}" for a, b in S.columns]
    SS.append(S.reset_index().assign(subset=sub))
    for h in HS:
        P = lambda m: Q[(Q.h == h) & (Q["head"] == m)].set_index(key).sort_index()
        t = P("dyncons")
        for ref, name in (("direct", "baseline-informed forecast"), ("last3_mean", "last-3-day mean"), ("baseline_mean", "preintervention mean")):
            r = P(ref); W = pd.DataFrame(dict(y=t.y, r=r.pred, t=t.pred)).dropna()
            W["d"] = (W.r - W.y) ** 2 - (W.t - W.y) ** 2
            ds = W.groupby(level=[0, 1]).d.mean().sort_index(); n = len(ds); lag = h - 1
            s = ds.mean() / math.sqrt(nw(ds.values, lag) / n) * math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
            pm = ds.groupby(level=0).mean(); tc = stats.ttest_1samp(pm, 0)
            mse_r, mse_t = ((W.r - W.y) ** 2).mean(), ((W.t - W.y) ** 2).mean()
            DD.append(dict(subset=sub, h=h, reference=name, n_samples=n, n_people=len(pm), mean_d=ds.mean(),
                           MSE_reduction_pct=100 * (1 - mse_t / mse_r),
                           t_cluster=tc.statistic, p_cluster=tc.pvalue, DM_HAC=s, p_HAC=2 * stats.t.sf(abs(s), n - 1),
                           people_dyn_better=int((pm > 0).sum())))
S = pd.concat(SS); D = pd.DataFrame(DD)
S.round(4).to_csv(out / "metrics_summary.csv", index=False); D.round(4).to_csv(out / "dm_test.csv", index=False)
pd.set_option("display.width", 250); print(S.round(3).to_string(index=False)); print(D.round(4).to_string(index=False))
