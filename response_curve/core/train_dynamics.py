"""
Behavioral-dynamics model of intervention response (fading / rebound) -- loss function and training code
========================================================================
Idea (proposal Eqs. 1-2)
  Daily total usage  y_hat_i(t) = b_i - s_i * exp(-k_i * t)          t = days since intervention start
    b_i : mean daily usage before the intervention (fixed to the observed value)
    s_i : initial reduction  -> the model outputs s_i = b_i * sigmoid(.)  (0 < s_i < b_i)
    k_i : rate at which the reduction fades (returns to baseline) -> the model outputs softplus(.)  (k_i > 0)
  An encoder (day-level CNN -> day-sequence LSTM) estimates s_i, k_i from the hourly history up to the forecast origin.
  The day-sequence LSTM receives each day vector together with 'daily total usage / b_i - 1' (relative change vs. usual).
  s_i and k_i have no ground-truth labels; the encoder weights are learned by back-propagating the forecast error through Eq. (1).

Loss function (theory-based)
  L = L_target + lambda_c * L_consistency + lambda_k * L_k
    L_target      : forecast error for daily usage H days after the origin     ((y_hat(t_target) - y) / b)^2
    L_consistency : the curve drawn with the same s_i, k_i must also explain the daily usage on intervention
                    days that are *already observed* (inside the input window)  mean of ((y_hat(t_d) - y_d) / b)^2
                    -> no target leakage (only days up to the origin are used), more training signal per person,
                       and constrains s_i, k_i to be meaningful parameters of the behavioral trajectory
    L_k           : (optional) weak prior keeping k away from extreme values  (log k - log k0)^2
  All errors are divided by b_i so that heavy users do not dominate the loss (evaluation is in minutes).

Comparators (same person-level folds)
  baseline_mean : y_hat = b_i (assumes no intervention effect)
  last3_mean    : y_hat = mean of the last 3 days including the origin
  curve_fit     : no neural network; per-person least-squares fit of Eq. (1) to observed intervention days -> predict t_target
  nn_direct     : same encoder + direct prediction head (no dynamics structure)
  nn_dynamics   : proposed model (encoder + Eq. (1) + theory-based loss)

Usage
  python train_dynamics.py --data dataset_1h.npz --out results
  python train_dynamics.py --make-synthetic synthetic_1h.npz       # generate synthetic data for code checks
Options: --folds 5 --repeats 3 --epochs 400 --lambda-c 0.5 --lambda-k 0.0 --seed 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

torch.set_num_threads(2)
K_MAX = 3.0          # upper bound of k (1/day)
EPS = 1e-6


# ======================================================================= data -> samples
def load_npz(path):
    z = np.load(path, allow_pickle=False)
    H = int(z["horizon"]) if "horizon" in z.files else 3
    data = dict(X=z["X"].astype(np.float32), X_mask=z["X_mask"], y=z["y"].astype(np.float32),
                y_mask=z["y_mask"], t=z["t_intervention_day"].astype(np.float32),
                ids=z["ids"] if "ids" in z.files else np.arange(1, len(z["X"]) + 1),
                features=list(z["features"]), H=H)
    return data


def build_samples(data, H):
    """One sample = (person i, forecast origin c). Conditions: the whole preintervention period is in the input (t_c >= -1),
    and the target day c+H lies in the intervention period (t >= 0) and is observed."""
    X, y, ym, t = data["X"], data["y"], data["y_mask"], data["t"]
    N, D = y.shape
    rows = []
    for i in range(N):
        base = (t[i] < 0) & (ym[i] == 1)
        if base.sum() < 3:
            continue
        b = float(np.nanmean(y[i][base]))
        for c in range(D):
            j = c + H
            if j >= D or np.isnan(t[i, c]) or np.isnan(t[i, j]):
                continue
            if t[i, c] < -1 or t[i, j] < 0 or ym[i, j] != 1:
                continue
            obs = [(t[i, d], y[i, d]) for d in range(c + 1) if t[i, d] >= 0 and ym[i, d] == 1]
            last = [y[i, d] for d in range(max(0, c - 2), c + 1) if ym[i, d] == 1]
            rows.append(dict(i=i, id=int(data["ids"][i]), c=c, t_cut=float(t[i, c]), t_tgt=float(t[i, j]),
                             y=float(y[i, j]), b=b, obs=obs,
                             last3=float(np.mean(last)) if last else b,
                             main=int(t[i, c] == 6)))
    return rows


# ======================================================================= model
class DayEncoder(nn.Module):
    """One day (24 steps x F features) -> vector. The same weights are shared across all days."""
    def __init__(self, F, ch=16, out=16):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(F, ch, 3, padding=1), nn.ReLU(),
                                  nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU())
        self.proj = nn.Linear(2 * ch, out)

    def forward(self, x):                      # x: [B, D, S, F]
        B, D, S, F = x.shape
        h = self.conv(x.reshape(B * D, S, F).transpose(1, 2))     # [B·D, ch, S]
        h = torch.cat([h.mean(-1), h.amax(-1)], -1)
        return torch.relu(self.proj(h)).reshape(B, D, -1)


class ReboundNet(nn.Module):
    """mode='dynamics' : Eq. (1) output / mode='direct' : direct prediction with the same encoder"""
    def __init__(self, F, mode="dynamics", hid=32, day_dim=16):
        super().__init__()
        self.mode = mode
        self.day = DayEncoder(F, out=day_dim)
        self.lstm = nn.LSTM(day_dim + 1, hid, batch_first=True)   # + that day's total usage / b_i
        n_in = hid + 2 + (1 if mode == "direct" else 0)   # + log b, t_cut (+ t_target)
        self.head = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, 2 if mode == "dynamics" else 1))

    def encode(self, x, lengths, rel):
        e = torch.cat([self.day(x), rel[..., None]], -1)
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return h[-1]

    def params(self, x, lengths, rel, b, t_cut):
        z = torch.cat([self.encode(x, lengths, rel), torch.log(b / 300.0)[:, None], (t_cut / 7.0)[:, None]], 1)
        o = self.head(z)
        s_frac = torch.sigmoid(o[:, 0])                      # s_i / b_i ∈ (0, 1)
        k = torch.clamp(nn.functional.softplus(o[:, 1]) + 1e-3, max=K_MAX)
        return s_frac, k

    @staticmethod
    def curve(b, s_frac, k, t):                              # Eq. (1)
        return b * (1.0 - s_frac * torch.exp(-k * t))

    def forward(self, x, lengths, rel, b, t_cut, t_tgt):
        if self.mode == "dynamics":
            s_frac, k = self.params(x, lengths, rel, b, t_cut)
            return self.curve(b, s_frac, k, t_tgt), s_frac, k
        z = torch.cat([self.encode(x, lengths, rel), torch.log(b / 300.0)[:, None],
                       (t_cut / 7.0)[:, None], (t_tgt / 7.0)[:, None]], 1)
        return b * (1.0 + self.head(z)[:, 0]), None, None


# ======================================================================= loss function
def theory_loss(model, batch, lam_c, lam_k, k0=0.2):
    x, L, rel, b, tc, tt, y, obs_t, obs_y, obs_m = batch
    pred, s_frac, k = model(x, L, rel, b, tc, tt)
    l_target = (((pred - y) / b) ** 2).mean()
    if model.mode != "dynamics":
        return l_target, dict(target=l_target.item())
    # curve consistency on intervention days already observed (up to the origin)
    curve_obs = ReboundNet.curve(b[:, None], s_frac[:, None], k[:, None], obs_t)
    err = ((curve_obs - obs_y) / b[:, None]) ** 2 * obs_m
    l_cons = (err.sum(1) / obs_m.sum(1).clamp(min=1)).mean()
    l_k = ((torch.log(k) - math.log(k0)) ** 2).mean()
    total = l_target + lam_c * l_cons + lam_k * l_k
    return total, dict(target=l_target.item(), cons=l_cons.item(), k_prior=l_k.item())


# ======================================================================= batch construction
class Batcher:
    def __init__(self, data, rows, mu, sd):
        self.X = (np.nan_to_num(data["X"]) - mu) / sd
        self.X[np.isnan(data["X"])] = 0.0
        self.daily = np.nan_to_num(data["y"])          # daily total usage (only values inside the input window are used)
        self.rows = rows
        self.maxobs = max([len(r["obs"]) for r in rows] + [1])

    def make(self, idx):
        rs = [self.rows[j] for j in idx]
        Lmax = max(r["c"] + 1 for r in rs)
        _, _, S, F = self.X.shape
        x = np.zeros((len(rs), Lmax, S, F), np.float32)
        rel = np.zeros((len(rs), Lmax), np.float32)
        ot = np.zeros((len(rs), self.maxobs), np.float32)
        oy = np.zeros_like(ot); om = np.zeros_like(ot)
        for n, r in enumerate(rs):
            x[n, :r["c"] + 1] = self.X[r["i"], :r["c"] + 1]          # input only up to the origin
            rel[n, :r["c"] + 1] = self.daily[r["i"], :r["c"] + 1] / r["b"] - 1.0
            for m, (tv, yv) in enumerate(r["obs"]):
                ot[n, m], oy[n, m], om[n, m] = tv, yv, 1.0
        T = lambda a: torch.tensor(np.asarray(a, np.float32))
        return (T(x), torch.tensor([r["c"] + 1 for r in rs]), T(rel), T([r["b"] for r in rs]),
                T([r["t_cut"] for r in rs]), T([r["t_tgt"] for r in rs]), T([r["y"] for r in rs]),
                T(ot), T(oy), T(om))


def feature_scaler(data, persons):
    x = data["X"][persons].reshape(-1, data["X"].shape[-1])
    mu, sd = np.nanmean(x, 0), np.nanstd(x, 0)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


# ======================================================================= training (parameter optimization)
def fit(data, rows, train_idx, val_idx, mode, args, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    persons = sorted({rows[j]["i"] for j in train_idx})
    mu, sd = feature_scaler(data, persons)
    bt = Batcher(data, rows, mu, sd)
    model = ReboundNet(data["X"].shape[-1], mode=mode, hid=args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, wait = np.inf, None, 0
    vb = bt.make(val_idx) if len(val_idx) else None
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        for s in range(0, len(perm), args.batch):
            batch = bt.make(perm[s:s + args.batch])
            loss, _ = theory_loss(model, batch, args.lambda_c, args.lambda_k)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if vb is not None:                        # early stopping on the validation users' target loss
            model.eval()
            with torch.no_grad():
                _, parts = theory_loss(model, vb, 0.0, 0.0)
            if parts["target"] < best - 1e-5:
                best, wait = parts["target"], 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= args.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, bt


def predict(model, bt, idx):
    model.eval()
    with torch.no_grad():
        b = bt.make(idx)
        pred, s_frac, k = model(*b[:6])
    out = dict(pred=pred.numpy())
    if s_frac is not None:
        out["s_frac"], out["k"] = s_frac.numpy(), k.numpy()
    return out


# ======================================================================= comparator without a neural network
def curve_fit_pred(r):
    """Per-person least-squares fit of Eq. (1) to the observed intervention days"""
    if len(r["obs"]) < 2:
        return r["last3"], np.nan, np.nan
    tt = np.array([o[0] for o in r["obs"]]); yy = np.array([o[1] for o in r["obs"]]); b = r["b"]
    f = lambda p: b * (1 - p[0] * np.exp(-p[1] * tt)) - yy
    sol = least_squares(f, x0=[0.2, 0.2], bounds=([0.0, 1e-3], [1.0, K_MAX]))
    s, k = sol.x
    return b * (1 - s * math.exp(-k * r["t_tgt"])), s, k


# ======================================================================= cross-validation
def run_cv(data, args):
    H = args.horizon or data["H"]
    rows = build_samples(data, H)
    if not rows:
        raise SystemExit("No trainable samples (need >= 3 preintervention days and an origin whose target day is in the intervention period)")
    groups = np.array([r["i"] for r in rows])
    persons = np.unique(groups)
    print(f"[data] {len(persons)} participants, {len(rows)} samples ({sum(r['main'] for r in rows)} main-analysis samples), "
          f"horizon {H} days, input features {data['features']}")
    preds = []
    if len(persons) < 2:
        print("[warning] only 1 participant, cross-validation impossible -> train and evaluate on the same person (code check only, do not interpret performance)")
        splits = [(np.arange(len(rows)), np.arange(len(rows)))]
        repeats = 1
    else:
        repeats = args.repeats
    for rep in range(repeats):
        if len(persons) >= 2:
            rng = np.random.RandomState(args.seed + rep)
            shuffled = {p: q for p, q in zip(persons, rng.permutation(persons))}   # change fold composition at every repeat
            g2 = np.array([shuffled[g] for g in groups])
            splits = list(GroupKFold(n_splits=min(args.folds, len(persons))).split(rows, groups=g2))
        for f, (tr, te) in enumerate(splits):
            # hold out 20% of the training users for early stopping (person level)
            tr_p = np.unique(groups[tr])
            rng = np.random.RandomState(1000 * rep + f)
            n_val = max(1, int(round(0.2 * len(tr_p)))) if len(tr_p) >= 5 else 0
            val_p = set(rng.choice(tr_p, n_val, replace=False)) if n_val else set()
            tr_in = np.array([j for j in tr if groups[j] not in val_p])
            va = np.array([j for j in tr if groups[j] in val_p], dtype=int)
            res = {}
            for mode in ("direct", "dynamics"):
                t0 = time.time()
                model, bt = fit(data, rows, tr_in, va, mode, args, seed=args.seed + 100 * rep + f)
                res[mode] = predict(model, bt, te)
                print(f"  rep{rep} fold{f} nn_{mode:<8s} train {len(tr_in)} / val {len(va)} / test {len(te)}  "
                      f"({time.time() - t0:.0f}s)")
            for n, j in enumerate(te):
                r = rows[j]
                cf, cs, ck = curve_fit_pred(r)
                preds.append(dict(repeat=rep, fold=f, id=r["id"], cutoff_t=r["t_cut"], target_t=r["t_tgt"],
                                  main=r["main"], b=r["b"], y=r["y"],
                                  baseline_mean=r["b"], last3_mean=r["last3"], curve_fit=cf,
                                  nn_direct=float(res["direct"]["pred"][n]),
                                  nn_dynamics=float(res["dynamics"]["pred"][n]),
                                  s_frac=float(res["dynamics"]["s_frac"][n]), k=float(res["dynamics"]["k"][n]),
                                  s_frac_curvefit=cs, k_curvefit=ck))
    return pd.DataFrame(preds)


def summarize(P):
    models = ["baseline_mean", "last3_mean", "curve_fit", "nn_direct", "nn_dynamics"]
    out = []
    for subset, Q in (("all", P), ("main", P[P["main"] == 1])):
        if not len(Q):
            continue
        for m in models:
            e = Q[m] - Q["y"]
            per_rep = Q.assign(ae=e.abs()).groupby("repeat")["ae"].mean()
            out.append(dict(subset=subset, model=m, n=len(Q) // max(1, Q["repeat"].nunique()),
                            MAE_min=e.abs().mean(), RMSE_min=math.sqrt((e ** 2).mean()),
                            rel_MAE=(e.abs() / Q["b"]).mean(),
                            MAE_sd_over_repeats=per_rep.std() if len(per_rep) > 1 else np.nan))
    return pd.DataFrame(out)


# ======================================================================= synthetic data (for code checks)
def make_synthetic(path, N=60, D=35, base_days=14, H=3, seed=0):
    """Synthetic participants following Eq. (1). k is generated to depend on SNS share and short-check ratio -> learnable signal for the encoder"""
    rng = np.random.RandomState(seed)
    F = ["usage_min", "n_sessions", "n_short_checks", "hedonic_min", "tod_sin", "tod_cos",
         "is_weekend", "is_intervention"]
    X = np.zeros((N, D, 24, len(F)), np.float32)
    y = np.zeros((N, D), np.float32)
    t = np.tile(np.arange(D) - base_days, (N, 1)).astype(np.float32)
    truth = []
    hrs = np.arange(24)
    for i in range(N):
        b = rng.lognormal(np.log(320), 0.35)
        hed = rng.beta(2, 2)                        # SNS/video share
        chk = rng.beta(2, 6)                        # short-check ratio
        s_frac = rng.uniform(0.15, 0.5)
        k = float(np.exp(-3.2 + 1.8 * hed + 2.0 * chk + rng.normal(0, 0.25)))
        peak = rng.uniform(19, 25)
        prof = np.exp(-0.5 * ((((hrs - peak) + 12) % 24 - 12) / rng.uniform(3, 6)) ** 2) + 0.05
        prof[(hrs >= 2) & (hrs < 7)] *= 0.1
        prof /= prof.sum()
        wk_off = rng.randint(0, 7)
        for d in range(D):
            tt = t[i, d]
            mean = b * (1 - s_frac * math.exp(-k * tt)) if tt >= 0 else b
            weekend = int((d + wk_off) % 7 in (5, 6))
            daily = min(mean * (1.1 if weekend else 1.0) * rng.lognormal(0, 0.12), 1300)
            hourly = rng.dirichlet(prof * 80) * daily
            hourly = np.minimum(hourly, 60)
            y[i, d] = hourly.sum()
            sess = rng.poisson(hourly / 12 + 0.3 * (hourly > 0))
            short = rng.binomial(sess, chk)
            X[i, d, :, 0] = hourly
            X[i, d, :, 1] = sess
            X[i, d, :, 2] = short
            X[i, d, :, 3] = hourly * np.clip(rng.normal(hed, 0.1, 24), 0, 1)
            X[i, d, :, 4] = np.sin(2 * np.pi * (hrs + 0.5) / 24)
            X[i, d, :, 5] = np.cos(2 * np.pi * (hrs + 0.5) / 24)
            X[i, d, :, 6] = weekend
            X[i, d, :, 7] = int(tt >= 0)
        truth.append(dict(id=i + 1, b=b, s_frac=s_frac, k=k, hedonic=hed, short_check=chk))
    np.savez_compressed(path, X=X, X_mask=np.ones((N, D, 24), np.int8), y=y, y_mask=np.ones((N, D), np.int8),
                        t_intervention_day=t, horizon=H, ids=np.arange(1, N + 1), features=np.array(F))
    pd.DataFrame(truth).to_csv(Path(path).with_suffix(".truth.csv"), index=False)
    print(f"[OK] synthetic data {path} (N={N}, D={D}) + true parameters {Path(path).with_suffix('.truth.csv')}")


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--make-synthetic")
    ap.add_argument("--horizon", type=int, default=None, help="if omitted, the value stored in the npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lambda-c", type=float, default=1.0, help="weight of the curve-consistency loss")
    ap.add_argument("--lambda-k", type=float, default=0.0, help="weight of the k prior loss")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.make_synthetic:
        make_synthetic(a.make_synthetic)
        return
    data = load_npz(a.data)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = run_cv(data, a)
    M = summarize(P)
    P.to_csv(out / "predictions.csv", index=False)
    M.to_csv(out / "metrics.csv", index=False)
    params = (P[P["main"] == 1].groupby("id")[["b", "s_frac", "k", "s_frac_curvefit", "k_curvefit"]].mean()
              .reset_index())
    params.to_csv(out / "person_params_main.csv", index=False)
    json.dump(vars(a), open(out / "config.json", "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 160)
    print("\n" + M.round(3).to_string(index=False))
    print(f"\n[OK] {out}/predictions.csv, metrics.csv, person_params_main.csv")


if __name__ == "__main__":
    main()
