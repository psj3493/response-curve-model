"""
Backbone comparison: MSE, RMSE, MAE, MAPE, R^2, relative improvement, Diebold-Mariano test
------------------------------------------------------------------------
Input : result folders of train_backbones.py (predictions.csv). Folders of the same backbone are merged.
Output:
  predictions_long.csv   : prediction and observed value per sample x model x seed (for re-running DM tests later)
  metrics_by_seed.csv    : metrics per seed
  metrics_summary.csv    : seed mean +/- SD per backbone and head
  improvement.csv        : relative improvement (%) of the target head over plain / direct
  dm_test.csv            : DM tests of the target head against direct, plain and the preintervention mean
DM test (loss = squared error, d = e_ref^2 - e_target^2, d > 0 means the target model is more accurate)
  - comparisons: direct (same b and loss) vs target, plain vs target, baseline_mean vs target
  - d is averaged over the 5 seeds for each sample
  - DM_HAC     : Newey-West variance over all samples (lag = H-1 = 2), ordered by person and origin (with Harvey small-sample correction)
  - DM_cluster : t test on per-person mean d, accounting for within-person correlation  <- more conservative (primary)
"""
import sys, glob, math, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
TGT = sys.argv[3] if len(sys.argv) > 3 else "dynamics"   # target (proposed) head: dynamics or dyncons (response curve + consistency loss)
H = 3
key = ["seed", "participant", "cutoff_t"]
base = ["participant", "cutoff_t", "target_t", "main", "b", "y", "baseline_mean", "last3_mean"]
frames = []
for f in sorted(glob.glob(str(root / "*" / "predictions.csv"))):
    d = pd.read_csv(f)
    for c in [c for c in d.columns if c.endswith("_plain") or c.endswith("_dynamics") or c.endswith("_direct") or c.endswith("_dyncons")]:
        bb, head = c.rsplit("_", 1)
        frames.append(d[["seed"] + base + [c]].rename(columns={c: "pred"}).assign(backbone=bb, head=head))
    frames.append(d[["seed"] + base].assign(backbone="reference", head="baseline_mean", pred=d["baseline_mean"]))
    frames.append(d[["seed"] + base].assign(backbone="reference", head="last3_mean", pred=d["last3_mean"]))
L = pd.concat(frames, ignore_index=True).drop(columns=["baseline_mean", "last3_mean"])
L = L.dropna(subset=["pred"]).drop_duplicates(subset=["backbone", "head"] + key)
L.to_csv(out / "predictions_long.csv", index=False)

def metrics(g):
    e = g.pred - g.y
    return pd.Series(dict(n=len(g), MSE=(e ** 2).mean(), RMSE=math.sqrt((e ** 2).mean()), MAE=e.abs().mean(),
                          MAPE=(e.abs() / g.y.abs()).mean() * 100,
                          R2=1 - (e ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()))
rows = []
for subset, Q in (("all", L), ("main", L[L.main == 1])):
    m = Q.groupby(["backbone", "head", "seed"]).apply(metrics, include_groups=False).reset_index()
    rows.append(m.assign(subset=subset))
M = pd.concat(rows); M.to_csv(out / "metrics_by_seed.csv", index=False)
S = M.groupby(["subset", "backbone", "head"])[["MSE", "RMSE", "MAE", "MAPE", "R2"]].agg(["mean", "std"])
S.columns = [f"{a}_{b}" for a, b in S.columns]; S = S.reset_index()
imp = []
for (sub, bb), g in S[S.backbone != "reference"].groupby(["subset", "backbone"]):
    if not (g["head"] == TGT).any(): continue
    dmc = g[g["head"] == TGT].iloc[0]
    for ref in ("plain", "direct"):
        if (g["head"] == ref).any():
            p = g[g["head"] == ref].iloc[0]
            imp.append(dict(subset=sub, backbone=bb, reference=ref, MSE_improve_pct=100 * (p.MSE_mean - dmc.MSE_mean) / p.MSE_mean,
                            MAPE_improve_pct=100 * (p.MAPE_mean - dmc.MAPE_mean) / p.MAPE_mean, R2_gain=dmc.R2_mean - p.R2_mean))
S.round(4).to_csv(out / "metrics_summary.csv", index=False); I = pd.DataFrame(imp); I.round(2).to_csv(out / "improvement.csv", index=False)

def nw_var(d, lag):
    d = d - d.mean(); n = len(d); v = (d @ d) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v
dm = []
for bb in sorted(set(L.backbone) - {"reference"}):
  for ref in ("direct", "plain", "baseline_mean"):
    for subset in ("all", "main"):
        Q = L[((L.backbone == bb) | ((L.backbone == "reference") & (L["head"] == "baseline_mean"))) & ((L.main == 1) if subset == "main" else True)]
        if ref not in set(Q["head"]) or TGT not in set(Q["head"]): continue
        W = Q.pivot_table(index=["participant", "cutoff_t", "seed"], columns="head", values="pred").join(
            Q.groupby(["participant", "cutoff_t", "seed"]).y.first())
        W = W.dropna(subset=[ref, TGT]); W["d"] = (W[ref] - W.y) ** 2 - (W[TGT] - W.y) ** 2
        ds = W.groupby(["participant", "cutoff_t"]).d.mean().sort_index()
        n = len(ds); dbar = ds.mean()
        lag = H - 1 if subset == "all" else 0
        stat = dbar / math.sqrt(nw_var(ds.values, lag) / n)
        stat *= math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
        p_hac = 2 * stats.t.sf(abs(stat), n - 1)
        pm = ds.groupby(level=0).mean(); tc = stats.ttest_1samp(pm, 0)
        dm.append(dict(backbone=bb, comparison=f"{ref} vs {TGT}", subset=subset, n_samples=n, n_people=len(pm), mean_d=dbar,
                       DM_HAC=stat, p_HAC=p_hac, DM_cluster_t=tc.statistic, p_cluster=tc.pvalue,
                       people_dyn_better=int((pm > 0).sum())))
D = pd.DataFrame(dm); D.round(4).to_csv(out / "dm_test.csv", index=False)
pd.set_option("display.width", 250)
print(S[S.subset == "all"].round(3).to_string(index=False)); print(I.round(2).to_string(index=False)); print(D.round(4).to_string(index=False))
