"""
Plug-and-play check of the dynamics module: swap only the backbone and compare "direct prediction" vs "backbone + Eq. (1)"
------------------------------------------------------------------------
Input  : the last 7 days up to the forecast origin, 1 day = 24 timesteps (1 hour), 8 features. Windows never cross participants.
Encoder: hierarchical. 24 hourly timesteps -> day vector (backbone), 7 days -> person vector h (same backbone type)
         backbones: lstm / gru / transformer / tcn
Heads (model names used in the manuscript in brackets)
  plain    : h -> y_hat (MSE on standardized y)                                                   [standard forecast]
  direct   : [h, log b, t_cut, t_target] -> y_hat = b(1 + o), loss ((y_hat - y)/b)^2
             (fair comparator with the same b input and loss as dynamics)                         [baseline-informed forecast]
  dynamics : [h, log b, t_cut] -> s, k -> y_hat = b(1 - s*exp(-k*t)), loss ((y_hat - y)/b)^2  (no consistency loss; ablation only)
  dyncons  : dynamics + curve-consistency loss on already-observed intervention days (lambda_c)  [response curve model, proposed]
b = observed preintervention mean (fixed). No early stopping, fixed number of epochs, several seeds, fixed person-level split.
"""
import sys, math, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("orig_code"); ap.add_argument("data"); ap.add_argument("out")   # orig_code = directory containing train_dynamics.py (core/)
ap.add_argument("--backbone", required=True, choices=["lstm", "gru", "transformer", "tcn"])
ap.add_argument("--heads", default="plain,dynamics", help="comma-separated: plain, direct, dynamics, dyncons (response curve + consistency loss)")
ap.add_argument("--lambda-c", type=float, default=1.0, help="weight of the consistency loss for dyncons")
ap.add_argument("--exclude", default="p161"); ap.add_argument("--n-train", type=int, default=60)
ap.add_argument("--n-folds", type=int, default=0, help="0 = hold-out (n-train training participants), k>0 = person-level k-fold cross-validation"); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--split-seed", type=int, default=0); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--seed-list", default="", help="e.g. 2,3 (for parallel runs; empty = 0..seeds-1)")
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--hidden", type=int, default=32)
ap.add_argument("--day-hidden", type=int, default=16); ap.add_argument("--input-days", type=int, default=7)
ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--horizon", type=int, default=0, help="forecast horizon (days). 0 = value stored in the data file (3)")
ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--threads", type=int, default=1)
A = ap.parse_args()
torch.set_num_threads(A.threads); torch.set_flush_denormal(True)   # avoid severe CPU slow-down caused by denormal floats
sys.path.insert(0, A.orig_code)
import train_dynamics as td
K_MAX = td.K_MAX


class SeqEnc(nn.Module):
    """[B, T, F] → [B, H]"""
    def __init__(self, kind, F, H, T):
        super().__init__()
        self.kind = kind
        if kind in ("lstm", "gru"):
            self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(F, H, batch_first=True)
        elif kind == "transformer":
            self.inp = nn.Linear(F, H); self.pos = nn.Parameter(torch.zeros(1, T, H))
            layer = nn.TransformerEncoderLayer(H, nhead=4, dim_feedforward=2 * H, dropout=0.0, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, num_layers=2)
        else:   # tcn: 3 causal dilated conv layers
            self.convs = nn.ModuleList([nn.Conv1d(F if i == 0 else H, H, 3, dilation=d) for i, d in enumerate((1, 2, 4))])
            self.res = nn.Conv1d(F, H, 1)

    def forward(self, x):
        if self.kind == "lstm":
            _, (h, _) = self.rnn(x); return h[-1]
        if self.kind == "gru":
            _, h = self.rnn(x); return h[-1]
        if self.kind == "transformer":
            return self.tf(self.inp(x) + self.pos[:, :x.shape[1]]).mean(1)
        z = x.transpose(1, 2); r = self.res(z)
        for c in self.convs:
            z = torch.relu(c(nn.functional.pad(z, (2 * c.dilation[0], 0))))
        return (z + r)[:, :, -1]


class Net(nn.Module):
    def __init__(self, kind, head, F, hid, day_hid, days):
        super().__init__()
        self.head_kind = head
        self.day = SeqEnc(kind, F, day_hid, 24); self.seq = SeqEnc(kind, day_hid, hid, days)
        n_in = {"plain": hid, "direct": hid + 3, "dynamics": hid + 2, "dyncons": hid + 2}[head]
        self.head = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, 2 if head in ("dynamics", "dyncons") else 1))

    def forward(self, x, b, tc, tt):                       # x: [B, days, 24, F]
        B, D, S, F = x.shape
        h = self.seq(self.day(x.reshape(B * D, S, F)).reshape(B, D, -1))
        if self.head_kind == "plain":
            return self.head(h)[:, 0], None, None
        if self.head_kind == "direct":
            o = self.head(torch.cat([h, torch.log(b / 300.0)[:, None], (tc / 7)[:, None], (tt / 7)[:, None]], 1))[:, 0]
            return b * (1 + o), None, None
        o = self.head(torch.cat([h, torch.log(b / 300.0)[:, None], (tc / 7)[:, None]], 1))
        s = torch.sigmoid(o[:, 0]); k = torch.clamp(nn.functional.softplus(o[:, 1]) + 1e-3, max=K_MAX)
        return b * (1 - s * torch.exp(-k * tt)), s, k


def main():
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(A.data); parts = [str(p).split("_")[0] for p in z["participants"]]
    data = td.load_npz(A.data); H = A.horizon if A.horizon > 0 else data["H"]; N, D, S, F = data["X"].shape
    keep = [i for i in range(N) if parts[i] not in A.exclude.split(",")]
    perm = np.random.RandomState(A.split_seed).permutation(keep)
    if A.n_folds > 0:                                    # person-level k-fold: split one permutation into k chunks; chunk `fold` is the test set
        folds = np.array_split(perm, A.n_folds)
        test_p = sorted(folds[A.fold].tolist()); train_p = sorted(set(perm.tolist()) - set(test_p))
    else:
        train_p, test_p = sorted(perm[:A.n_train].tolist()), sorted(perm[A.n_train:].tolist())
    json.dump(dict(train=[parts[i] for i in train_p], test=[parts[i] for i in test_p],
                   **{k: v for k, v in vars(A).items() if k not in ("orig_code", "data", "out")}),
              open(out / "config_split.json", "w"), ensure_ascii=False, indent=1)
    rows = td.build_samples(data, H)
    assert all(r["c"] + 1 >= A.input_days for r in rows)
    tr = [j for j, r in enumerate(rows) if r["i"] in train_p]; te = [j for j, r in enumerate(rows) if r["i"] in test_p]
    flat = data["X"][train_p].reshape(-1, F); mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0); sd[sd < 1e-6] = 1
    Xs = np.nan_to_num((data["X"] - mu) / sd).astype(np.float32)          # [N, D, 24, F]
    ytr = np.array([rows[j]["y"] for j in tr]); ym, ysd = ytr.mean(), ytr.std() + 1e-6
    T = lambda a: torch.tensor(np.asarray(a, np.float32))

    maxobs = max(1, max(len(r["obs"]) for r in rows))
    OT = np.zeros((len(rows), maxobs), np.float32); OY = np.zeros_like(OT); OM = np.zeros_like(OT)
    for n, r in enumerate(rows):                         # intervention days observed up to the origin (for the consistency loss, within the same person)
        for m, (tv, yv) in enumerate(r["obs"]):
            OT[n, m], OY[n, m], OM[n, m] = tv, yv, 1

    def batch(idx):
        rs = [rows[j] for j in idx]
        x = np.stack([Xs[r["i"], r["c"] + 1 - A.input_days:r["c"] + 1] for r in rs])   # last `input_days` days of one person
        idx = np.asarray(idx); ot, oy, om = OT[idx], OY[idx], OM[idx]
        return (T(x), T([r["b"] for r in rs]), T([r["t_cut"] for r in rs]), T([r["t_tgt"] for r in rs]), T([r["y"] for r in rs]),
                T(ot), T(oy), T(om))

    test_b = batch(te)
    P = pd.concat([pd.DataFrame([dict(participant=parts[rows[j]["i"]], cutoff_t=rows[j]["t_cut"], target_t=rows[j]["t_tgt"],
                                      main=rows[j]["main"], b=rows[j]["b"], y=rows[j]["y"], baseline_mean=rows[j]["b"],
                                      last3_mean=rows[j]["last3"]) for j in te]).assign(seed=s) for s in ([int(v) for v in A.seed_list.split(",")] if A.seed_list else range(A.seeds))], ignore_index=True)
    for head in A.heads.split(","):
        col = f"{A.backbone}_{head}"
        for seed in ([int(v) for v in A.seed_list.split(",")] if A.seed_list else range(A.seeds)):
            t0 = time.time(); torch.manual_seed(seed); rng = np.random.RandomState(seed)
            model = Net(A.backbone, head, F, A.hidden, A.day_hidden, A.input_days)
            opt = torch.optim.Adam(model.parameters(), lr=A.lr, weight_decay=A.wd)
            for ep in range(A.epochs):
                model.train(); order = rng.permutation(tr)
                for s0 in range(0, len(order), A.batch):
                    x, b, tc, tt, y, ot, oy, om = batch(order[s0:s0 + A.batch])
                    p, s_, k_ = model(x, b, tc, tt)
                    loss = ((p - (y - ym) / ysd) ** 2).mean() if head == "plain" else (((p - y) / b) ** 2).mean()
                    if head == "dyncons":                # the same curve must also explain the intervention days already observed
                        c = b[:, None] * (1 - s_[:, None] * torch.exp(-k_[:, None] * ot))
                        e = ((c - oy) / b[:, None]) ** 2 * om
                        loss = loss + A.lambda_c * (e.sum(1) / om.sum(1).clamp(min=1)).mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            model.eval()
            with torch.no_grad():
                p, s, k = model(*test_b[:4])
            m = P.seed == seed
            P.loc[m, col] = p.numpy() * ysd + ym if head == "plain" else p.numpy()
            if s is not None:
                P.loc[m, col + "_s_frac"] = s.numpy(); P.loc[m, col + "_k"] = k.numpy()
            print(f"{col} seed{seed} {time.time() - t0:.0f}s", flush=True)
            P.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
