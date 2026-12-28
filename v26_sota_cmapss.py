"""
V26 -- task-specific C-MAPSS architectures under the label-horizon sweep (round 2, R2-2.1).

Reviewer 2 asks whether the label-horizon effect survives on architectures designed for
C-MAPSS, and on FD002-FD004 as well as FD001. Two published architectures are run here,
each at its own published configuration; the only thing varied is the label horizon R_max.

  DCNN  Li, Ding & Sun (2018), Reliab. Eng. Syst. Saf. 172, 1-11.
        Four convolution layers of ten filters, kernel 10 along time, a fifth of one
        filter, kernel 3, tanh throughout; dropout 0.5; a 100-unit layer; Xavier normal
        initialisation; Adam at 1e-3 for 200 epochs then 1e-4 for 50, batch 512.
        Window 30 (FD001, FD003), 20 (FD002), 15 (FD004). Inputs scaled to [-1, 1].
  DAST  Zhang, Song & Li (2022), IEEE Trans. Instrum. Meas. 71 (arXiv:2106.15842).
        A sensor encoder and a time-step encoder in parallel, two blocks each, four heads,
        width 64; the two outputs concatenated along the token axis and layer-normalised;
        one decoder block attending to the fused map; a 64-unit ReLU layer and a linear
        output. RAdam at 1e-3, batch 256, 100 epochs, RMSE loss, dropout 0.2. Window 40
        (FD001, FD003) and 60 (FD002, FD004). Inputs min-max scaled to [0, 1], with the
        window mean and least-squares slope of each sensor appended as further channels.
        The decoder reads the last DEC_LEN steps of the window; the paper does not state
        this length and 5 is our choice. This is "dast", a reading of the paper's text. The
        paper's results use "dastc", which follows the authors' public code where it differs
        from the text (see DAST_VARIANTS below); at R_max = 125 it reproduces the published
        errors more closely on FD002-FD004 and equally on FD001.
  DMIX  Dual-Mixer, Fu, Hu, Peng & Chu (2024), Reliab. Eng. Syst. Saf. 251, 110398
        (arXiv:2401.16462; code github.com/fuen1590/PhmDeepLearningProjects, MIT licence).
        Without the supervised contrastive training (FSGRI), which the paper reports as a
        separate row. A linear embedding of the 14 sensors to width 32 and six dual-path
        mixer layers, each an MLP over the window axis and one over the feature axis (both
        widening by two, GELU), with residual LayerNorms, the two paths exchanging gated
        features; two output gates, their sum flattened to one linear output. "dmix" follows
        the authors' training script: window 30, inputs min-max scaled to [-1, 1] on the
        training engines, a fifth of the training engines held out (seed 2023) for early
        stopping with patience 5, Adam at 1e-3, batch 1024, at most 100 epochs, dropout 0,
        target (min(RUL, R_max) + 1) / (R_max + 1). "dmix_text" follows the paper's text
        where it differs: Adam at 1e-2, batch 128, 100 epochs, no held-out engines. The
        paper scores normalised RMSE over every window of every test engine at least one
        window long; rmse_paper reproduces that score at R_max = 125.

All three use the fourteen sensors that vary (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14,
s15, s17, s20, s21). A test engine shorter than the window is padded at the front with its
first observation (the Dual-Mixer authors' code drops such engines; rmse_paper does too).

Scored against the official test RUL as published (rmse_true), which is the convention of
the paper's label-horizon table (Table 6 of Revision 2), and against that RUL capped at 125
(rmse_cap125), which is how both papers score.

usage:  python v26_sota_cmapss.py --models dcnn,dast --fds FD001,FD002 \
            --rmax 50,125 --seeds 42,7,13 [--epochs-scale 1.0] [--data DIR] [--out DIR]
        python v26_sota_cmapss.py --plan dcnn:FD001:131,dast:FD004:150 --seeds 42,7,13
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15",
           "s17", "s20", "s21"]
COLS = ["unit", "cycle", "op1", "op2", "op3"] + ["s%d" % i for i in range(1, 22)]
WINDOW = {"dcnn": {"FD001": 30, "FD002": 20, "FD003": 30, "FD004": 15},
          "dast": {"FD001": 40, "FD002": 60, "FD003": 40, "FD004": 60}}
DEC_LEN = 5

# DAST as the authors' code (github.com/Zzzsdu/DAST) has it, where that differs from the
# paper's text, which "dast" follows: no dropout anywhere, no mask in the decoder, an output
# of ELU then one linear layer, no positional encoding on the decoder input, the target
# divided by its cap, the window statistics (per-sensor slope and mean, min-max scaled on the
# training windows) appended as two further rows of the window rather than as channels, and
# a test engine shorter than the window resampled to its length by a cubic spline. "dastc"
# takes all of these; the single-change variants isolate the ones most likely to matter.
DAST_VARIANTS = {
    "dast":        dict(p=0.2, causal=True, head="relu64", dec_pe=True, stats="channels",
                        norm_y=False, short="pad"),
    "dastc":       dict(p=0.0, causal=False, head="elu", dec_pe=False, stats="rows",
                        norm_y=True, short="spline"),
    "dast_norm":   dict(p=0.2, causal=True, head="relu64", dec_pe=True, stats="channels",
                        norm_y=True, short="pad"),
    "dast_nodrop": dict(p=0.0, causal=True, head="relu64", dec_pe=True, stats="channels",
                        norm_y=False, short="pad"),
    "dast_rows":   dict(p=0.2, causal=True, head="relu64", dec_pe=True, stats="rows",
                        norm_y=False, short="pad"),
}
for _v in DAST_VARIANTS:
    WINDOW.setdefault(_v, WINDOW["dast"])
WINDOW["dcnn_norm"] = WINDOW["dcnn"]
WINDOW["dmix"] = WINDOW["dmix_text"] = {fd: 30 for fd in ("FD001", "FD002", "FD003", "FD004")}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def find_data(root):
    hits = glob.glob(os.path.join(root, "**", "train_FD001.txt"), recursive=True)
    if not hits:
        raise FileNotFoundError("train_FD001.txt not found under %s" % root)
    return os.path.dirname(hits[0])


def load(ddir, fd):
    rd = lambda n: pd.read_csv(os.path.join(ddir, n), sep=r"\s+", header=None,
                               engine="python")
    tr, te = rd("train_%s.txt" % fd), rd("test_%s.txt" % fd)
    tr.columns = te.columns = COLS[:tr.shape[1]]
    rul = rd("RUL_%s.txt" % fd).iloc[:, 0].to_numpy(float)
    return tr, te, rul


def scale(tr, te, lo_hi):
    lo, hi = tr[SENSORS].min(), tr[SENSORS].max()
    rng = (hi - lo).replace(0, 1.0)
    a, b = lo_hi
    out = []
    for d in (tr, te):
        d = d.copy()
        d[SENSORS] = a + (b - a) * (d[SENSORS] - lo) / rng
        out.append(d)
    return out


def scale_on(fit, dfs, lo_hi):
    """Min-max scale the sensors of every frame in dfs with the statistics of fit (the
    training engines that are not held out)."""
    lo, hi = fit[SENSORS].min(), fit[SENSORS].max()
    rng = (hi - lo).replace(0, 1.0)
    a, b = lo_hi
    out = []
    for d in dfs:
        d = d.copy()
        d[SENSORS] = a + (b - a) * (d[SENSORS] - lo) / rng
        out.append(d)
    return out


def windows_test_all(df, win, rul, cap=125.0):
    """Every window of every test engine at least one window long, labelled as the
    Dual-Mixer code labels it: (min(RUL, cap) + 1) / min(life, cap + 1), where life is the
    engine's last observed cycle plus its true RUL and RUL is life less the window's last
    cycle."""
    X, lab = [], []
    for (_, g), r in zip(df.groupby("unit"), rul):
        v = g[SENSORS].to_numpy(np.float32)
        n = len(v)
        if n < win:
            continue
        life = n + r
        X.append(np.stack([v[i - win:i] for i in range(win, n + 1)]))
        rul_t = life - np.arange(win, n + 1, dtype=np.float64)
        lab.append((np.minimum(rul_t, cap) + 1.0) / min(life, cap + 1.0))
    return np.concatenate(X), np.concatenate(lab).astype(np.float32)


def windows_train(df, win):
    X, R = [], []
    for _, g in df.groupby("unit"):
        v = g[SENSORS].to_numpy(np.float32)
        n = len(v)
        if n < win:
            continue
        X.append(np.stack([v[i - win:i] for i in range(win, n + 1)]))
        R.append(np.arange(n - win, -1, -1, dtype=np.float32))
    return np.concatenate(X), np.concatenate(R)


def windows_test(df, win, short="pad"):
    """The last window of each test engine. An engine shorter than the window is padded at
    the front with its first observation ("pad"), or resampled to the window's length by an
    interpolating cubic spline in each channel ("spline"), as the DAST authors' code does."""
    X = []
    for _, g in df.groupby("unit"):
        v = g[SENSORS].to_numpy(np.float32)
        if len(v) < win:
            if short == "spline":
                from scipy.interpolate import splev, splrep
                x1 = np.linspace(0, win - 1, len(v))
                xn = np.linspace(0, win - 1, win)
                v = np.stack([splev(xn, splrep(x1, v[:, c])) for c in range(v.shape[1])],
                             axis=1).astype(np.float32)
            else:
                v = np.concatenate([np.repeat(v[:1], win - len(v), axis=0), v])
        X.append(v[-win:])
    return np.stack(X)


def _slope_mean(X):
    T = X.shape[1]
    t = np.arange(T, dtype=np.float32)
    t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    return np.einsum("t,btc->bc", t, X), X.mean(axis=1)


def add_stats(X):
    """Append each sensor's window mean and least-squares slope as further channels."""
    T = X.shape[1]
    slope, mean = _slope_mean(X)
    return np.concatenate([X, np.repeat(mean[:, None, :], T, 1),
                           np.repeat(slope[:, None, :], T, 1)], axis=2)


def add_stats_rows(Xtr, Xte):
    """Append each sensor's window slope and mean as two further rows of the window, each
    min-max scaled with the statistics of the training windows."""
    out = []
    feats = [_slope_mean(Xtr), _slope_mean(Xte)]
    for k in range(2):                       # slope, then mean
        lo, hi = feats[0][k].min(axis=0), feats[0][k].max(axis=0)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        out.append([((f[k] - lo) / rng)[:, None, :].astype(np.float32) for f in feats])
    return (np.concatenate([Xtr, out[0][0], out[1][0]], axis=1),
            np.concatenate([Xte, out[0][1], out[1][1]], axis=1))


# ---------------------------------------------------------------------------
# DCNN (Li, Ding & Sun 2018)
# ---------------------------------------------------------------------------
class DCNN(nn.Module):
    def __init__(self, win, nf, filters=10, k=10, fc=100):
        super().__init__()
        layers, cin = [], 1
        for _ in range(4):
            layers += [nn.Conv2d(cin, filters, (k, 1), padding="same"), nn.Tanh()]
            cin = filters
        layers += [nn.Conv2d(cin, 1, (3, 1), padding="same"), nn.Tanh()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5),
                                  nn.Linear(win * nf, fc), nn.Tanh(), nn.Linear(fc, 1))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):                       # x: (B, T, C)
        return self.head(self.conv(x.unsqueeze(1))).squeeze(1)


# ---------------------------------------------------------------------------
# DAST (Zhang, Song & Li 2022)
# ---------------------------------------------------------------------------
def positional(n, d):
    pe = torch.zeros(n, d)
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class EncLayer(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        x = self.n1(x + self.drop(self.att(x, x, x, need_weights=False)[0]))
        return self.n2(x + self.drop(self.ff(x)))


class DecLayer(nn.Module):
    def __init__(self, d, h, p, causal=True):
        super().__init__()
        self.causal = causal
        self.self_att = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.cross = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x, mem):
        L = x.shape[1]
        mask = (torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
                if self.causal else None)
        x = self.n1(x + self.drop(self.self_att(x, x, x, attn_mask=mask,
                                                need_weights=False)[0]))
        x = self.n2(x + self.drop(self.cross(x, mem, mem, need_weights=False)[0]))
        return self.n3(x + self.drop(self.ff(x)))


class DAST(nn.Module):
    """win is the number of rows of an input window (the window length, plus two when the
    window statistics are appended as rows); nf the number of channels."""

    def __init__(self, win, nf, d=64, h=4, n_enc=2, n_dec=1, p=0.2, dec_len=DEC_LEN,
                 causal=True, head="relu64", dec_pe=True):
        super().__init__()
        self.dec_len, self.dec_pe = dec_len, dec_pe
        self.emb_s = nn.Linear(win, d)          # each sensor's series becomes a token
        self.emb_t = nn.Linear(nf, d)           # each time step becomes a token
        self.emb_d = nn.Linear(nf, d)
        self.register_buffer("pe", positional(win, d))
        self.enc_s = nn.ModuleList([EncLayer(d, h, p) for _ in range(n_enc)])
        self.enc_t = nn.ModuleList([EncLayer(d, h, p) for _ in range(n_enc)])
        self.fuse = nn.LayerNorm(d)
        self.dec = nn.ModuleList([DecLayer(d, h, p, causal) for _ in range(n_dec)])
        if head == "relu64":                    # the paper's Table II
            self.out = nn.Sequential(nn.Flatten(), nn.Linear(dec_len * d, 64), nn.ReLU(),
                                     nn.Linear(64, 1))
        else:                                   # the authors' code: ELU, one linear layer
            self.out = nn.Sequential(nn.Flatten(), nn.ELU(), nn.Linear(dec_len * d, 1))

    def forward(self, x):                       # x: (B, T, C)
        s = self.emb_s(x.transpose(1, 2))
        for layer in self.enc_s:
            s = layer(s)
        t = self.emb_t(x) + self.pe[: x.shape[1]]
        for layer in self.enc_t:
            t = layer(t)
        mem = self.fuse(torch.cat([s, t], dim=1))
        y = self.emb_d(x[:, -self.dec_len:, :])
        if self.dec_pe:
            y = y + self.pe[x.shape[1] - self.dec_len:x.shape[1]]
        for layer in self.dec:
            y = layer(y, mem)
        return self.out(y).squeeze(1)


# ---------------------------------------------------------------------------
# Dual-Mixer (Fu, Hu, Peng & Chu 2024)
# ---------------------------------------------------------------------------
class Gate(nn.Module):
    """A sigmoid gate from one linear map over the last axis, applied elementwise."""

    def __init__(self, n):
        super().__init__()
        self.lin = nn.Linear(n, n)

    def forward(self, x):
        return torch.sigmoid(self.lin(x)) * x


class DualLayer(nn.Module):
    """One dual-path mixer layer as the authors' code has it. Path 1 is mixed along the window
    axis, path 2 along the feature axis; each is updated by the other's gated features, path 1
    first, and path 2 then with the updated path 1."""

    def __init__(self, win, d, p):
        super().__init__()
        self.block1 = nn.Sequential(nn.Linear(win, 2 * win), nn.GELU(), nn.Dropout(p),
                                    nn.Linear(2 * win, win), nn.Dropout(p))
        self.block2 = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p),
                                    nn.Linear(2 * d, d), nn.Dropout(p))
        self.ln1, self.ln3 = nn.LayerNorm(win), nn.LayerNorm(win)
        self.ln2, self.ln4 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.gat1, self.gat2 = Gate(win), Gate(d)

    def forward(self, x1, x2):                   # both (B, T, D)
        x1 = x1.transpose(1, 2)                  # (B, D, T)
        x1 = self.ln1(self.block1(x1) + x1)
        x2 = self.ln2(self.block2(x2) + x2)
        x1 = self.ln3(x1 + self.gat2(x2).transpose(1, 2))
        x2 = self.ln4(x2 + self.gat1(x1).transpose(1, 2))
        return x1.transpose(1, 2), x2


class DualMixer(nn.Module):
    def __init__(self, win, nf, d=32, n_layers=6, p=0.0):
        super().__init__()
        self.emb = nn.Linear(nf, d)
        self.layers = nn.ModuleList([DualLayer(win, d, p) for _ in range(n_layers)])
        self.out_gat1, self.out_gat2 = Gate(win), Gate(d)
        self.out = nn.Linear(win * d, 1)

    def forward(self, x):                        # x: (B, T, C)
        f1 = f2 = self.emb(x)
        for layer in self.layers:
            f1, f2 = layer(f1, f2)
        z = self.out_gat1(f1.transpose(1, 2)).transpose(1, 2) + self.out_gat2(f2)
        return self.out(z.flatten(1)).squeeze(1)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_es(model, Xtr, ytr, Xva, yva, cfg, seed):
    """Training as the Dual-Mixer code does it: MSE, and when held-out engines are given,
    early stopping on their loss with the given patience, reloading the best weights when it
    stops early (the weights of the last epoch are kept when it does not). Returns the model
    and the number of epochs run."""
    import copy
    torch.manual_seed(seed)
    np.random.seed(seed)
    dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                    batch_size=cfg["batch"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = cfg["opt"](model.parameters(), lr=cfg["lr"])
    mse = nn.MSELoss()
    best, bad, state = float("inf"), 0, None
    for ep in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            mse(model(xb), yb).backward()
            opt.step()
        if Xva is None:
            continue
        val = float(np.mean((predict(model, Xva) - yva) ** 2))
        if val < best:
            best, bad, state = val, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                model.load_state_dict(state)
                return model, ep + 1
    return model, cfg["epochs"]


def train(model, Xtr, ytr, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                    batch_size=cfg["batch"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = cfg["opt"](model.parameters(), lr=cfg["lr"])
    mse = nn.MSELoss()
    for ep in range(cfg["epochs"]):
        if cfg.get("drop_at") and ep == cfg["drop_at"]:
            for g in opt.param_groups:
                g["lr"] = cfg["lr2"]
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = mse(model(xb), yb)
            if cfg["rmse_loss"]:
                loss = torch.sqrt(loss + 1e-8)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for i in range(0, len(X), 4096):
        out.append(model(torch.tensor(X[i:i + 4096]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out)


def score(pred, true):
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def config(model, scale_epochs):
    if model in ("dmix", "dmix_text"):
        e = max(1, round(100 * scale_epochs))
        code = model == "dmix"
        return dict(opt=torch.optim.Adam, lr=1e-3 if code else 1e-2, epochs=e,
                    batch=1024 if code else 128, rmse_loss=False, lo_hi=(-1.0, 1.0),
                    stats=False, norm_y="dmix", short="pad", val=0.2 if code else 0.0,
                    patience=5)
    if model in ("dcnn", "dcnn_norm"):
        # "dcnn_norm": the same network and schedule, with the target divided by its cap, as
        # the LSTM of Section 7.3 has it, so that the horizon changes the shape of the
        # target and not the scale the network must output
        e = max(1, round(250 * scale_epochs))
        return dict(opt=torch.optim.Adam, lr=1e-3, lr2=1e-4, drop_at=round(200 * e / 250),
                    epochs=e, batch=512, rmse_loss=False, lo_hi=(-1.0, 1.0), stats=False,
                    norm_y=model == "dcnn_norm", short="pad")
    e = max(1, round(100 * scale_epochs))
    v = DAST_VARIANTS[model]
    return dict(opt=torch.optim.RAdam, lr=1e-3, epochs=e, batch=256, rmse_loss=True,
                lo_hi=(0.0, 1.0), stats=v["stats"], norm_y=v["norm_y"], short=v["short"],
                net=dict(p=v["p"], causal=v["causal"], head=v["head"], dec_pe=v["dec_pe"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="dcnn,dast")
    ap.add_argument("--fds", default="FD001,FD002,FD003,FD004")
    ap.add_argument("--rmax", default="50,125")
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--epochs-scale", type=float, default=1.0)
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    # model:fd:rmax items, run in place of every combination of --models, --fds and --rmax;
    # used for the horizon equation (20) predicts for each architecture and subset
    ap.add_argument("--plan", default="")
    a = ap.parse_args()

    ddir = find_data(a.data)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "v26_runs.csv")
    done = set()
    if os.path.exists(out):
        p = pd.read_csv(out)
        done = set(zip(p.fd, p.model, p.rmax, p.seed))
    print("device", DEVICE, "| data", ddir, "| resuming", len(done), "rows", flush=True)

    if a.plan:
        jobs = {}
        for item in a.plan.split(","):
            name, fd, rmax = item.split(":")
            jobs.setdefault(fd, {}).setdefault(name, []).append(float(rmax))
    else:
        jobs = {fd: {name: [float(r) for r in a.rmax.split(",")]
                     for name in a.models.split(",")} for fd in a.fds.split(",")}

    for fd, by_model in jobs.items():
        tr0, te0, rul = load(ddir, fd)
        for name, rmaxes in by_model.items():
            cfg = config(name, a.epochs_scale)
            win = WINDOW[name][fd]
            Xva = Rva = Xall = lab_all = None
            if cfg.get("val") is not None:
                # Dual-Mixer: a fifth of the training engines held out (seed 2023, as the
                # authors' code) and the scaler fitted on the rest
                units = np.array(sorted(tr0.unit.unique()))
                held = set(np.random.RandomState(2023).choice(
                    units, int(len(units) * cfg["val"]), replace=False)) if cfg["val"] else set()
                fit_df = tr0[~tr0.unit.isin(held)]
                tr, te = scale_on(fit_df, (tr0, te0), cfg["lo_hi"])
                Xtr, R = windows_train(tr[~tr.unit.isin(held)], win)
                if held:
                    Xva, Rva = windows_train(tr[tr.unit.isin(held)], win)
                Xall, lab_all = windows_test_all(te, win, rul)
            else:
                tr, te = scale(tr0, te0, cfg["lo_hi"])
                Xtr, R = windows_train(tr, win)
            Xte = windows_test(te, win, cfg["short"])
            if cfg["stats"] == "rows":
                Xtr, Xte = add_stats_rows(Xtr, Xte)
            elif cfg["stats"]:
                Xtr, Xte = add_stats(Xtr), add_stats(Xte)
            for rmax in rmaxes:
                # the target in cycles, or divided by its cap; Dual-Mixer's label is
                # (min(RUL, cap) + 1) / (cap + 1), which its code uses at cap 125
                if cfg["norm_y"] == "dmix":
                    mul, off = rmax + 1.0, 1.0
                else:
                    mul, off = (rmax if cfg["norm_y"] else 1.0), 0.0
                to_y = lambda r: ((np.minimum(r, rmax) + off) / mul).astype(np.float32)
                ytr = to_y(R)
                yva = to_y(Rva) if Xva is not None else None
                for seed in [int(s) for s in a.seeds.split(",")]:
                    if (fd, name, rmax, seed) in done:
                        continue
                    t0 = time.time()
                    ep_run = cfg["epochs"]
                    if name.startswith("dcnn"):
                        net = DCNN(win, Xtr.shape[2]).to(DEVICE)
                        net = train(net, Xtr, ytr, cfg, seed)
                    elif name.startswith("dmix"):
                        net = DualMixer(win, Xtr.shape[2]).to(DEVICE)
                        net, ep_run = train_es(net, Xtr, ytr, Xva, yva, cfg, seed)
                    else:
                        net = DAST(Xtr.shape[1], Xtr.shape[2], **cfg["net"]).to(DEVICE)
                        net = train(net, Xtr, ytr, cfg, seed)
                    pred = np.clip(predict(net, Xte) * mul - off, 0.0, None)
                    # how well the network fits its own training target, in cycles, on a
                    # fixed sample of training windows: a run that failed to train shows here
                    idx = np.random.RandomState(0).choice(len(Xtr), min(4096, len(Xtr)),
                                                          replace=False)
                    fit = predict(net, Xtr[idx]) * mul - off
                    # the score the Dual-Mixer paper reports, at its own cap only
                    rmse_paper = (float(np.sqrt(np.mean((predict(net, Xall) - lab_all) ** 2)))
                                  if Xall is not None and rmax == 125.0 else float("nan"))
                    row = dict(fd=fd, model=name, rmax=rmax, seed=seed, window=win,
                               epochs=cfg["epochs"], n_train=len(Xtr),
                               rmse_true=float(np.sqrt(np.mean((pred - rul) ** 2))),
                               rmse_cap125=float(np.sqrt(np.mean(
                                   (pred - np.minimum(rul, 125.0)) ** 2))),
                               score=score(pred, rul), secs=round(time.time() - t0, 1),
                               rmse_train=float(np.sqrt(np.mean(
                                   (fit - (ytr[idx] * mul - off)) ** 2))),
                               pred_mean=float(pred.mean()), pred_sd=float(pred.std()),
                               epochs_run=ep_run, rmse_paper=rmse_paper)
                    pd.DataFrame([row]).to_csv(out, mode="a", index=False,
                                               header=not os.path.exists(out))
                    print("%s %-4s Rmax=%5.0f seed=%-3d RMSE=%6.2f (cap125 %6.2f, train %6.2f,"
                          " pred %5.1f+-%4.1f) %6.1fs, %d epochs, paper score %.4f"
                          % (fd, name, rmax, seed, row["rmse_true"], row["rmse_cap125"],
                             row["rmse_train"], row["pred_mean"], row["pred_sd"],
                             row["secs"], ep_run, rmse_paper), flush=True)


if __name__ == "__main__":
    main()
