"""
Like-for-like comparison: same input and same LSTM encoder, only the output head differs
------------------------------------------------------------------------
Input  : --input-days 1 -> the 24 hours of the origin day (24 timesteps); 0 -> everything from day 1 to the origin. 8 features (same for all models)
         b (preintervention mean) and the observed daily totals used in the consistency loss enter only the output equation / loss, not the input
Encoder: a single nn.LSTM(8 -> hidden) (same structure and size for every model, no CNN); --hier: hourly LSTM -> day-level LSTM
Heads
  lstm_plain    : h -> y_hat direct regression (MSE on standardized y)                  <- standard LSTM
  lstm_direct   : [h, log b, t_cut, t_target] -> y_hat = b(1+o), loss ((y_hat-y)/b)^2   <- adds b information only
  lstm_dyn_noC  : [h, log b, t_cut] -> s, k -> Eq. (1), loss ((y_hat-y)/b)^2             <- dynamics output only
  lstm_dynamics : above + curve-consistency loss (lambda_c = 1)                           <- proposed model
Training: no early stopping, fixed number of epochs, several model-initialization seeds, fixed person-level split
Samples are always cut within one person (X[i, :origin]); the LSTM state starts from zero in every batch
"""
import sys, math, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("orig_code"); ap.add_argument("data"); ap.add_argument("out")   # orig_code = directory containing train_dynamics.py (core/)
ap.add_argument("--exclude", default="p161"); ap.add_argument("--n-train", type=int, default=60)
ap.add_argument("--n-folds", type=int, default=0, help="0 = hold-out (n-train training participants), k>0 = person-level k-fold cross-validation"); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--split-seed", type=int, default=0); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--hidden", type=int, default=32)
ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--lambda-c", type=float, default=1.0)
ap.add_argument("--models", default="lstm_plain,lstm_direct,lstm_dyn_noC,lstm_dynamics")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--predict-train", action="store_true", help="also save predictions, s and k of the training users (in-sample) to predictions_train.csv")
ap.add_argument("--hier", action="store_true", help="hourly (24 timesteps) LSTM -> day-level LSTM (requires a fixed number of input days)")
ap.add_argument("--input-days", type=int, default=0, help="0 = everything from day 1 to the origin, 1 = the origin day only (24 timesteps)")
A = ap.parse_args()
torch.set_num_threads(A.threads); torch.set_flush_denormal(True)
sys.path.insert(0, A.orig_code)
import train_dynamics as td        # sample construction (build_samples) and the curve-fit baseline are reused unchanged

K_MAX = td.K_MAX


class Net(nn.Module):
    def __init__(self, F, kind, hid, hier=False, day_hid=16):
        super().__init__()
        self.kind, self.hier = kind, hier
        if hier:
            self.day_lstm = nn.LSTM(F, day_hid, batch_first=True)    # 24 hourly timesteps -> day vector
            self.lstm = nn.LSTM(day_hid, hid, batch_first=True)      # day-level sequence
        else:
            self.lstm = nn.LSTM(F, hid, batch_first=True)
        n_in = {"lstm_plain": hid, "lstm_direct": hid + 3}.get(kind, hid + 2)
        n_out = 1 if kind in ("lstm_plain", "lstm_direct") else 2
        self.head = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, n_out))

    def forward(self, x, L, b, tc, tt):
        if self.hier:                                                # x: [B, days x 24, F], same length for every sample
            B, T, F = x.shape
            _, (hd, _) = self.day_lstm(x.reshape(B * T // 24, 24, F))
            _, (h, _) = self.lstm(hd[-1].reshape(B, T // 24, -1)); h = h[-1]
        else:
            packed = nn.utils.rnn.pack_padded_sequence(x, L, batch_first=True, enforce_sorted=False)
            _, (h, _) = self.lstm(packed); h = h[-1]
        if self.kind == "lstm_plain":
            return self.head(h)[:, 0], None, None                 # standardized y
        lb = torch.log(b / 300.0)[:, None]
        if self.kind == "lstm_direct":
            o = self.head(torch.cat([h, lb, (tc / 7)[:, None], (tt / 7)[:, None]], 1))[:, 0]
            return b * (1 + o), None, None
        o = self.head(torch.cat([h, lb, (tc / 7)[:, None]], 1))
        s = torch.sigmoid(o[:, 0]); k = torch.clamp(nn.functional.softplus(o[:, 1]) + 1e-3, max=K_MAX)
        return b * (1 - s * torch.exp(-k * tt)), s, k


def main():
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(A.data); parts = [str(p).split("_")[0] for p in z["participants"]]
    data = td.load_npz(A.data); H = data["H"]; N, D, S, F = data["X"].shape
    keep = [i for i in range(N) if parts[i] not in A.exclude.split(",")]
    perm = np.random.RandomState(A.split_seed).permutation(keep)
    if A.n_folds > 0:                                    # person-level k-fold: split one permutation into k chunks; chunk `fold` is the test set
        folds = np.array_split(perm, A.n_folds)
        test_p = sorted(folds[A.fold].tolist()); train_p = sorted(set(perm.tolist()) - set(test_p))
    else:
        train_p, test_p = sorted(perm[:A.n_train].tolist()), sorted(perm[A.n_train:].tolist())
    json.dump(dict(train=[parts[i] for i in train_p], test=[parts[i] for i in test_p], excluded=A.exclude, encoder="day LSTM(24) -> day-level LSTM" if A.hier else "hourly LSTM",
                   **{k: v for k, v in vars(A).items() if k not in ("orig_code", "data", "out", "exclude")}),
              open(out / "config_split.json", "w"), ensure_ascii=False, indent=1)
    rows = td.build_samples(data, H)
    tr = [j for j, r in enumerate(rows) if r["i"] in train_p]; te = [j for j, r in enumerate(rows) if r["i"] in test_p]
    # input standardization: statistics from training users only, missing values -> 0
    flat = data["X"][train_p].reshape(-1, F); mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0); sd[sd < 1e-6] = 1
    Xs = np.nan_to_num((data["X"] - mu) / sd).reshape(N, D * S, F).astype(np.float32)
    ytr = np.array([rows[j]["y"] for j in tr]); ym, ysd = ytr.mean(), ytr.std() + 1e-6
    maxobs = max(len(r["obs"]) for r in rows)

    def batch(idx):
        rs = [rows[j] for j in idx]
        st = [0 if A.input_days == 0 else max(0, r["c"] + 1 - A.input_days) * S for r in rs]
        L = [(r["c"] + 1) * S - a for r, a in zip(rs, st)]
        x = np.zeros((len(rs), max(L), F), np.float32)
        ot = np.zeros((len(rs), maxobs), np.float32); oy = np.zeros_like(ot); om = np.zeros_like(ot)
        for n, r in enumerate(rs):
            x[n, :L[n]] = Xs[r["i"], st[n]:st[n] + L[n]]              # within one person only (up to the origin)
            for m, (tv, yv) in enumerate(r["obs"]):
                ot[n, m], oy[n, m], om[n, m] = tv, yv, 1
        T = lambda a: torch.tensor(np.asarray(a, np.float32))
        return (T(x), torch.tensor(L), T([r["b"] for r in rs]), T([r["t_cut"] for r in rs]), T([r["t_tgt"] for r in rs]),
                T([r["y"] for r in rs]), T(ot), T(oy), T(om))

    def loss_fn(model, bt):
        x, L, b, tc, tt, y, ot, oy, om = bt
        p, s, k = model(x, L, b, tc, tt)
        if model.kind == "lstm_plain":
            return ((p - (y - ym) / ysd) ** 2).mean()
        l = (((p - y) / b) ** 2).mean()
        if model.kind == "lstm_dynamics":
            c = b[:, None] * (1 - s[:, None] * torch.exp(-k[:, None] * ot))
            e = ((c - oy) / b[:, None]) ** 2 * om
            l = l + A.lambda_c * (e.sum(1) / om.sum(1).clamp(min=1)).mean()
        return l

    test_b = batch(te)
    train_b = batch(tr) if A.predict_train else None; Ttr = []
    P = [dict(participant=parts[rows[j]["i"]], cutoff_t=rows[j]["t_cut"], target_t=rows[j]["t_tgt"], main=rows[j]["main"],
              b=rows[j]["b"], y=rows[j]["y"], baseline_mean=rows[j]["b"], last3_mean=rows[j]["last3"],
              curve_fit=td.curve_fit_pred(rows[j])[0]) for j in te]
    P = pd.concat([pd.DataFrame(P).assign(seed=s) for s in range(A.seeds)], ignore_index=True)
    for kind in A.models.split(","):
        for seed in range(A.seeds):
            t0 = time.time(); torch.manual_seed(seed); rng = np.random.RandomState(seed)
            model = Net(F, kind, A.hidden, hier=A.hier); opt = torch.optim.Adam(model.parameters(), lr=A.lr, weight_decay=A.wd)
            for ep in range(A.epochs):
                model.train()
                order = rng.permutation(tr)
                for s0 in range(0, len(order), A.batch):
                    loss = loss_fn(model, batch(order[s0:s0 + A.batch]))
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            model.eval()
            with torch.no_grad():
                p, s, k = model(*test_b[:5])
            if A.predict_train:
                with torch.no_grad():
                    ptr, s_tr, k_tr = model(*train_b[:5])
                Ttr.append(pd.DataFrame(dict(seed=seed, participant=[parts[rows[j]["i"]] for j in tr], cutoff_t=[rows[j]["t_cut"] for j in tr],
                                             main=[rows[j]["main"] for j in tr], b=[rows[j]["b"] for j in tr], y=[rows[j]["y"] for j in tr],
                                             **{kind: ptr.numpy() * ysd + ym if kind == "lstm_plain" else ptr.numpy()},
                                             **({f"{kind}_s_frac": s_tr.numpy(), f"{kind}_k": k_tr.numpy()} if s_tr is not None else {}))))
                pd.concat(Ttr).to_csv(out / "predictions_train.csv", index=False)
            p = p.numpy() * ysd + ym if kind == "lstm_plain" else p.numpy()
            m = P.seed == seed
            P.loc[m, kind] = p
            if s is not None:
                P.loc[m, f"{kind}_s_frac"] = s.numpy(); P.loc[m, f"{kind}_k"] = k.numpy()
            print(f"{kind} seed{seed} {time.time() - t0:.0f}s", flush=True)
            P.to_csv(out / "predictions.csv", index=False)
    models = ["baseline_mean", "last3_mean", "curve_fit"] + A.models.split(",")
    M = []
    for subset, Q in (("all", P), ("main", P[P.main == 1])):
        for mname in models:
            for seed, g in Q.groupby("seed"):
                e = g[mname] - g["y"]
                M.append(dict(subset=subset, model=mname, seed=seed, n=len(g), MSE=(e ** 2).mean(),
                              RMSE=math.sqrt((e ** 2).mean()), MAE=e.abs().mean(), rel_MAE=(e.abs() / g.b).mean()))
    M = pd.DataFrame(M); M.to_csv(out / "metrics_by_seed.csv", index=False)
    Sm = M.groupby(["subset", "model"], sort=False)[["MSE", "RMSE", "MAE", "rel_MAE"]].agg(["mean", "std"]).round(3)
    Sm.to_csv(out / "metrics_summary.csv"); pd.set_option("display.width", 200); print(Sm.to_string())


if __name__ == "__main__":
    main()
