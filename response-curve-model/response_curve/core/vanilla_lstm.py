"""
Standard LSTM comparator (no dynamics structure, no theory-based loss)
------------------------------------------------------------------------
Input : hourly sequence of the last 7 days (168 hours) x 8 features up to the forecast origin
Output: daily total usage H days after the origin (direct regression, MSE on standardized y)
  - none of the elements of our approach are used (b_i, day CNN, relative change vs. usual, consistency loss)
  - training: every 7-day window of the training users (all origins with an observed target day)
  - evaluation: same samples as train_dynamics.py (target day in the intervention period, origin t >= -1)

Usage
  person-level cross-validation : python vanilla_lstm.py --data dataset_1h.npz --out res_lstm --mode cv
  within-person temporal split  : python vanilla_lstm.py --data dataset_1h.npz --out res_lstm --mode temporal --test-days 7
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

from train_dynamics import load_npz, build_samples

torch.set_num_threads(2)
LOOKBACK = 7


class VanillaLSTM(nn.Module):
    def __init__(self, F, hid=32):
        super().__init__()
        self.lstm = nn.LSTM(F, hid, batch_first=True)
        self.out = nn.Linear(hid, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.out(h[-1])[:, 0]


def windows(data, H, persons, max_cutoff=None):
    """Training 7-day windows: (person, origin) pairs with a 7-day history and an observed target day"""
    y, ym = data["y"], data["y_mask"]
    out = []
    for i in persons:
        D = len(y[i])
        for c in range(LOOKBACK - 1, D - H):
            if max_cutoff is not None and c + H > max_cutoff:
                continue
            if ym[i, c + H] == 1 and not np.isnan(data["t"][i, c + H]):
                out.append((i, c, float(y[i, c + H])))
    return out


def tensor_x(Xn, items, S):
    x = np.stack([Xn[i, c - LOOKBACK + 1:c + 1].reshape(LOOKBACK * S, -1) for i, c, *_ in items])
    return torch.tensor(x, dtype=torch.float32)


def train_predict(data, H, train_items, test_items, args, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    X = data["X"]; S = X.shape[2]
    persons = sorted({i for i, *_ in train_items})
    flat = X[persons].reshape(-1, X.shape[-1])
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0); sd[sd < 1e-6] = 1
    Xn = np.nan_to_num((X - mu) / sd)
    ys = np.array([t[2] for t in train_items]); ym, ysd = ys.mean(), ys.std() + 1e-6
    # use the last 15% of the training windows as validation for early stopping
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(train_items))
    nv = max(1, int(0.15 * len(perm)))
    va, tr = perm[:nv], perm[nv:]
    xtr, ytr = tensor_x(Xn, [train_items[j] for j in tr], S), torch.tensor((ys[tr] - ym) / ysd, dtype=torch.float32)
    xva, yva = tensor_x(Xn, [train_items[j] for j in va], S), torch.tensor((ys[va] - ym) / ysd, dtype=torch.float32)
    model = VanillaLSTM(X.shape[-1], args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, state, wait = np.inf, None, 0
    for ep in range(args.epochs):
        model.train()
        p = np.random.permutation(len(tr))
        for s in range(0, len(p), args.batch):
            b = p[s:s + args.batch]
            loss = ((model(xtr[b]) - ytr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = ((model(xva) - yva) ** 2).mean().item()
        if v < best - 1e-5:
            best, wait, state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(tensor_x(Xn, test_items, S)).numpy() * ysd + ym
    return pred, ep + 1


def evaluate(rows, pred):
    P = pd.DataFrame([dict(id=r["id"], cutoff_t=r["t_cut"], target_t=r["t_tgt"], main=r["main"], b=r["b"],
                           y=r["y"], baseline_mean=r["b"], last3_mean=r["last3"], vanilla_lstm=p)
                      for r, p in zip(rows, pred)])
    out = []
    for subset, Q in (("all", P), ("main", P[P["main"] == 1])):
        for m in ("baseline_mean", "last3_mean", "vanilla_lstm"):
            if len(Q):
                e = Q[m] - Q["y"]
                out.append(dict(subset=subset, model=m, n=len(Q), MAE_min=e.abs().mean(),
                                RMSE_min=math.sqrt((e ** 2).mean()), rel_MAE=(e.abs() / Q["b"]).mean()))
    return P, pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="res_lstm")
    ap.add_argument("--mode", choices=["cv", "temporal"], default="cv")
    ap.add_argument("--test-days", type=int, default=7, help="temporal: evaluate samples whose target day is within the last N days")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = load_npz(a.data); H = data["H"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in build_samples(data, H) if r["c"] >= LOOKBACK - 1]
    N = len(data["y"])
    preds = np.full(len(rows), np.nan)

    if a.mode == "cv":
        groups = np.array([r["i"] for r in rows])
        for f, (_, te) in enumerate(GroupKFold(n_splits=min(a.folds, N)).split(rows, groups=groups)):
            test_p = set(groups[te])
            train_items = windows(data, H, [i for i in range(N) if i not in test_p])
            p, ep = train_predict(data, H, train_items, [(rows[j]["i"], rows[j]["c"]) for j in te], a, a.seed + f)
            preds[te] = p
            print(f"  fold{f}: {len(train_items)} training windows, {len(te)} test samples, {ep} epochs")
    else:
        # chronological split within a person (or everyone): evaluate samples whose target day is in the last test-days days
        D = data["y"].shape[1]
        cut = D - a.test_days - 1                      # upper bound of the training windows' target day (0-based)
        te = [j for j, r in enumerate(rows) if r["c"] + H > cut]
        train_items = windows(data, H, range(N), max_cutoff=cut)
        p, ep = train_predict(data, H, train_items, [(rows[j]["i"], rows[j]["c"]) for j in te], a, a.seed)
        preds[te] = p
        rows = [rows[j] for j in te]; preds = preds[te]
        print(f"  temporal: {len(train_items)} training windows (target day <= day {cut + 1}), {len(te)} test samples, {ep} epochs")

    P, M = evaluate(rows, preds)
    P.to_csv(out / "predictions.csv", index=False); M.to_csv(out / "metrics.csv", index=False)
    print("\n" + M.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
