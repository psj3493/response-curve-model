"""
Additional evaluations of the main 5-fold cross-validation (run after evaluate_backbones.py).
------------------------------------------------------------------------
Input : <eval_dir>/predictions_long.csv   (from evaluate_backbones.py, with plain / direct / dynamics / dyncons heads)
        <types_dir>/person_periods_79.csv, person_sk_79.csv  (observed response types, from type_analysis.py)
        dataset_1h.npz                      (weekend flag of each target day)
Output (written to <eval_dir>):
  dm_vs_simple_baselines.csv : DM tests of the response curve model (dyncons) vs the last-3-day mean and the preintervention mean
  dm_between_backbones.csv   : person-level t tests between backbones (all with the response curve model)
  ablation_consistency_dm.csv: response curve without (dynamics) vs with (dyncons) the consistency loss
  error_breakdown.csv        : MSE of seed-averaged predictions by origin phase, target weekday/weekend and response type
  people_better_by_type.csv  : number of participants for whom dyncons beats each simple baseline, by response type
  shrinkage_toward_b.csv     : how far predictions move away from b, and whether they move in the observed direction
For all person-level tests: d = e_ref^2 - e_target^2 per sample (averaged over seeds), then averaged per participant;
one-sample t test of the per-participant means against 0 (d > 0 means the target model is more accurate).
Usage : python evaluate_extra.py <eval_dir> <types_dir> <dataset_1h.npz>
"""
import sys, math, itertools, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

ev, ty, npz = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
H = 3
BB = ["lstm", "gru", "transformer", "tcn"]
NAME = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer", "tcn": "TCN"}
key = ["participant", "cutoff_t"]
L = pd.read_csv(ev / "predictions_long.csv")
TYPE = pd.read_csv(ty / "person_periods_79.csv", encoding="utf-8-sig").set_index("participant")["type"]


def model(bb, head):
    """Rows of one model indexed by (participant, cutoff_t, seed)."""
    q = L[(L.backbone == bb) & (L["head"] == head)]
    return q.groupby(key + ["seed"]).agg(pred=("pred", "first"), y=("y", "first"), main=("main", "first"))


def person_test(target, ref, main_only=False):
    """d = e_ref^2 - e_target^2, averaged over seeds per sample, then per participant; t test on per-participant means."""
    if main_only:
        target, ref = target[target.main == 1], ref[ref.main == 1]
    d = ((ref.pred - ref.y) ** 2 - (target.pred - target.y) ** 2).dropna()
    pm = d.groupby(level=[0, 1]).mean().groupby(level=0).mean()
    t = stats.ttest_1samp(pm, 0)
    return dict(mean_d=pm.mean(), t=t.statistic, p=t.pvalue, A_better=int((pm > 0).sum()), n=len(pm)), pm


# ---------------- 1. DM vs simple baselines (same procedure as evaluate_backbones.py)
def nw_var(d, lag):
    d = d - d.mean(); n = len(d); v = (d @ d) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


TGT = "dyncons"
dm = []
for bb in BB:
    for ref in ("last3_mean", "baseline_mean"):
        Q = L[(L.backbone == bb) | ((L.backbone == "reference") & (L["head"] == ref))]
        W = Q.pivot_table(index=["participant", "cutoff_t", "seed"], columns="head", values="pred").join(
            Q.groupby(["participant", "cutoff_t", "seed"]).y.first())
        W = W.dropna(subset=[ref, TGT]); W["d"] = (W[ref] - W.y) ** 2 - (W[TGT] - W.y) ** 2
        ds = W.groupby(["participant", "cutoff_t"]).d.mean().sort_index()
        n = len(ds); dbar = ds.mean(); lag = H - 1
        stat = dbar / math.sqrt(nw_var(ds.values, lag) / n)
        stat *= math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
        pm = ds.groupby(level=0).mean(); tc = stats.ttest_1samp(pm, 0)
        dm.append(dict(backbone=bb, comparison=f"{ref} vs {TGT}", subset="all", n_samples=n, n_people=len(pm), mean_d=dbar,
                       DM_HAC=stat, p_HAC=2 * stats.t.sf(abs(stat), n - 1), DM_cluster_t=tc.statistic, p_cluster=tc.pvalue,
                       people_dyn_better=int((pm > 0).sum())))
pd.DataFrame(dm).to_csv(ev / "dm_vs_simple_baselines.csv", index=False)

# ---------------- 2. between backbones (response curve model), ordered by MSE
mse = {bb: ((model(bb, TGT).pred - model(bb, TGT).y) ** 2).mean() for bb in BB}
order = sorted(BB, key=mse.get)
rows = []
for j in range(1, len(order)):
    for i in range(j):
        a, b = order[i], order[j]
        r, _ = person_test(model(a, TGT), model(b, TGT))
        rows.append(dict(**r, A=NAME[a], B=NAME[b]))
pd.DataFrame(rows).to_csv(ev / "dm_between_backbones.csv", index=False)

# ---------------- 3. ablation: consistency loss
rows = []
for bb in BB:
    for subset in ("all", "main"):
        r, _ = person_test(model(bb, "dyncons"), model(bb, "dynamics"), main_only=subset == "main")
        rows.append(dict(**r, backbone=bb, subset=subset, comparison="curve only (dynamics) vs curve + consistency (dyncons)"))
pd.DataFrame(rows).to_csv(ev / "ablation_consistency_dm.csv", index=False)

# ---------------- 4. error breakdown (seed-averaged predictions)
z = np.load(npz)
parts = [str(p).split("_")[0] for p in z["participants"]]
weekend = {(p, float(z["t_intervention_day"][i, d])): z["X"][i, d, 0, 6] for i, p in enumerate(parts) for d in range(z["X"].shape[1])}
S = L.groupby(["backbone", "head"] + key).agg(pred=("pred", "mean"), y=("y", "first"), b=("b", "first"), tt=("target_t", "first")).reset_index()
S["e2"] = (S.pred - S.y) ** 2
S["phase"] = np.where(S.cutoff_t >= 7, "origin 7 to 17", "origin -1 to 6")
S["wk"] = [{1: "weekend", 0: "weekday"}.get(weekend[(p, t)]) for p, t in zip(S.participant, S.tt)]
# NOTE: the published error_breakdown.csv took the type labels from person_sk_79.csv, which lists only participants with an
# intervention-day-6 origin (78; p083 has none), so p083 is missing from the type columns there. Kept for exact reproduction.
TYPE_SK = pd.read_csv(ty / "person_sk_79.csv", encoding="utf-8-sig").set_index("participant")["type"]
S["type"] = S.participant.map(TYPE_SK)
parts_ = [S.pivot_table(index=["backbone", "head"], columns=g, values="e2", aggfunc="mean").add_prefix(f"{g}:") for g in ("phase", "wk", "type")]
pd.concat(parts_, axis=1).reset_index().to_csv(ev / "error_breakdown.csv", index=False)

# ---------------- 5. participants better than simple baselines, by type
rows = []
for bb in BB:
    for ref in ("last3_mean", "baseline_mean"):
        _, pm = person_test(model(bb, TGT), model("reference", ref))
        for t, g in pm.groupby(pm.index.map(TYPE)):
            rows.append(dict(backbone=bb, reference=ref, type=t, n=len(g), model_better=int((g > 0).sum())))
pd.DataFrame(rows).to_csv(ev / "people_better_by_type.csv", index=False)

# ---------------- 6. shrinkage toward b
rows = []
for bb in BB:
    for head in ("plain", "direct", "dyncons"):
        q = S[(S.backbone == bb) & (S["head"] == head)]
        rows.append(dict(backbone=bb, head=head, median_abs_dev_from_b=((q.pred - q.b).abs() / q.b).median(),
                         corr_predDev_obsDev=np.corrcoef(q.pred - q.b, q.y - q.b)[0, 1]))
pd.DataFrame(rows).to_csv(ev / "shrinkage_toward_b.csv", index=False)
print("written to", ev)
