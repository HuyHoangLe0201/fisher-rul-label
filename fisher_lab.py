"""
fisher_lab.py — shared harness for the MSSP round-1 revision experiments.

Replicates the label / physics / model pipeline of
Fisher_Optimal_Label_Experiment_v12.ipynb (the version behind the submitted
manuscript) and adds what the reviewers asked for:

  * heteroscedastic Fisher information  I(tau) = (dy*/dtau)^2 / sigma^2(tau)
  * label-invariant evaluation in tau / cycle space (inverse-label mapping)
  * real (fitted) battery parameters instead of hard-coded ones
  * attention / TCN / PINN architectures
  * truncated-history parameter estimation (prospective setting)

Everything is deterministic given a seed. No plotting here; scripts plot.
"""

from __future__ import annotations

import glob
import hashlib
import os
import warnings

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import integrate, optimize
from scipy.signal import savgol_filter

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------
# Set MSSP_DATA_ROOT to the directory holding the two public datasets; see README.md
# for the expected layout. The fallback is the authors' own location, kept so that the
# runs recorded in results/ can be traced to the machine that produced them.
DATA_ROOT = os.environ.get(
    "MSSP_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)
PRONOSTIA = os.path.join(DATA_ROOT, "phm-ieee-2012-data-challenge-dataset-master")
PRONOSTIA_LEARN = os.path.join(PRONOSTIA, "Learning_set")
PRONOSTIA_TEST = os.path.join(PRONOSTIA, "Test_set")
PRONOSTIA_FULL = os.path.join(PRONOSTIA, "Full_Test_Set")
NASA_BATTERY = os.path.join(DATA_ROOT, "NASABattery")

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "_cache")
RESULT_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")
for _d in (CACHE_DIR, RESULT_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

SEEDS = [42, 7, 13, 99, 2024]
TAU = np.linspace(0.0, 1.0, 500)
TAU_FINE = np.linspace(0.0, 1.0, 1000)

BEARING_WIN = 20
BATTERY_WIN = 30


# ============================================================================
# 1. degradation models  (y*(tau): 1 = healthy, 0 = failed)
# ============================================================================
def y_linear(tau):
    return 1.0 - np.asarray(tau, float)


def y_power(tau, beta):
    """Paris' law / power-law degradation."""
    return 1.0 - np.asarray(tau, float) ** beta


def y_exp(tau, alpha):
    """Exponential degradation (IGBT / Coffin-Manson class)."""
    tau = np.asarray(tau, float)
    return (np.exp(-alpha * tau) - np.exp(-alpha)) / (1.0 - np.exp(-alpha))


def y_battery(tau, ab, b):
    """Stretched-exponential (Arrhenius / SEI + knee)."""
    tau = np.asarray(tau, float)
    return (np.exp(-ab * tau ** b) - np.exp(-ab)) / (1.0 - np.exp(-ab))


PHYS = {"power": y_power, "exp": y_exp, "battery": y_battery, "linear": y_linear}


# ============================================================================
# 2. Fisher information, optimal label, diagnostics
# ============================================================================
def sigma2_const(tau, s0=1.0):
    return np.full_like(np.asarray(tau, float), s0 ** 2)


def sigma2_growing(tau, s0=1.0, c=0.0, p=2.0):
    """sigma^2(tau) = s0^2 (1 + c tau^p)   — Corollary 3 noise model."""
    return (s0 ** 2) * (1.0 + c * np.asarray(tau, float) ** p)


def fisher_info(y_func, tau, sigma2=None, **kw):
    """I_RUL(tau) = (dy*/dtau)^2 / sigma^2(tau).

    sigma2 : None (constant, == notebook v12 behaviour) or callable(tau).
    """
    tau = np.asarray(tau, float)
    dy = np.gradient(y_func(tau, **kw), tau)
    I = dy ** 2
    if sigma2 is not None:
        I = I / np.maximum(sigma2(tau), 1e-12)
    return I


def fisher_label_from_I(I, tau):
    """g*(tau) = int_tau^1 sqrt(I) / int_0^1 sqrt(I)   (Theorem 1)."""
    sqI = np.sqrt(np.maximum(I, 0.0))
    cumrev = integrate.cumulative_trapezoid(sqI[::-1], tau[::-1], initial=0)[::-1]
    return cumrev / (cumrev[0] + 1e-12)


def fisher_label(y_func, tau, sigma2=None, **kw):
    return fisher_label_from_I(fisher_info(y_func, tau, sigma2=sigma2, **kw), tau)


def compute_CVI(y_func, tau, sigma2=None, **kw):
    """Coefficient of variation of I -- the statistic used in the submitted manuscript.

    Superseded by compute_CV_sqrtI: this one only enters the cost ratio through a
    second-order expansion, and it is finite only for beta > 3/4 (power law) or
    b > 3/4 (stretched exponential).
    """
    I = fisher_info(y_func, tau, sigma2=sigma2, **kw)
    return float(np.std(I) / (np.mean(I) + 1e-12))


def compute_CV_sqrtI(y_func, tau, sigma2=None, **kw):
    """Coefficient of variation of sqrt(I). This is the exact diagnostic.

    For the linear label |g'| = 1, so J_lin = int I dtau = E[I]; for the optimal label
    J_opt = (int sqrt(I) dtau)^2 = (E[sqrt I])^2. Hence

        J_lin / J_opt = E[I] / (E[sqrt I])^2 = 1 + Var(sqrt I)/(E sqrt I)^2
                      = 1 + CV^2(sqrt I)                                  (exact)

    verified to machine precision for beta in [0.6, 30]. The manuscript's
    1 + CV_I^2/4 is the second-order expansion of this identity and departs from it by
    33 % at beta = 6. Finiteness requires only E[I] < infinity, i.e. beta > 1/2, against
    beta > 3/4 for CV_I.
    """
    I = fisher_info(y_func, tau, sigma2=sigma2, **kw)
    tau = np.asarray(tau, float)
    EI = float(np.trapezoid(I, tau))
    Es = float(np.trapezoid(np.sqrt(np.maximum(I, 0.0)), tau))
    return float(np.sqrt(max(EI - Es ** 2, 0.0)) / (Es + 1e-15))


def cost_ratio(y_func, tau, sigma2=None, **kw):
    """J_lin / J_opt = 1 + CV^2(sqrt I), exactly."""
    return 1.0 + compute_CV_sqrtI(y_func, tau, sigma2=sigma2, **kw) ** 2


def delta_powerlaw(beta):
    """Proposition 1 closed-form misspecification gap for y* = 1 - tau^beta."""
    return 1.0 / (2.0 * beta + 1.0) - 2.0 / (beta + 2.0) + 1.0 / 3.0


def J_functional(g, I, tau):
    """J[g] = int I/|g'| dtau, evaluated on a grid (for Theorem-2 checks)."""
    gp = np.abs(np.gradient(np.asarray(g, float), tau))
    gp = np.maximum(gp, 1e-9)
    return float(np.trapezoid(I / gp, tau))


# ---------------------------------------------------------------------------
# piecewise-linear label — BOTH definitions, because the manuscript text and
# the v12 notebook disagree (see revision notes).
#   "paper" : y = min{Rmax, 1 - tau}            (clipped, continuous)
#   "code"  : y = 1.0 if tau < 1-Rmax else 1-tau (flat-then-linear, jumps)
# Both coincide with the linear label for tau >= 1 - Rmax.
# ---------------------------------------------------------------------------
def pw_linear(tau, rmax=0.8, variant="paper"):
    tau = np.asarray(tau, float)
    if variant == "paper":
        return np.minimum(rmax, 1.0 - tau)
    if variant == "code":
        return np.where(tau < (1.0 - rmax), 1.0, 1.0 - tau)
    raise ValueError(variant)


def pw_linear_breakpoint(rmax=0.8):
    """tau above which PW-linear is identical to the linear label."""
    return 1.0 - rmax


# ---------------------------------------------------------------------------
# label inversion -> label-invariant evaluation
# ---------------------------------------------------------------------------
def invert_label(pred, g_grid, tau_grid):
    """Map a prediction in label space back to normalised time tau.

    g must be (weakly) decreasing in tau. Ties/flat regions are resolved by
    taking the mid-point of the flat stretch, which is the minimum-risk choice
    under squared error.
    """
    g = np.asarray(g_grid, float)
    t = np.asarray(tau_grid, float)
    order = np.argsort(g)                      # ascending g
    g_s, t_s = g[order], t[order]
    # collapse duplicate g values to their mean tau so np.interp is well posed
    uniq, idx = np.unique(np.round(g_s, 12), return_inverse=True)
    t_u = np.zeros_like(uniq)
    np.add.at(t_u, idx, t_s)
    cnt = np.zeros_like(uniq)
    np.add.at(cnt, idx, 1.0)
    t_u = t_u / np.maximum(cnt, 1)
    p = np.clip(np.asarray(pred, float), uniq.min(), uniq.max())
    return np.interp(p, uniq, t_u)


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a - b)))


# ============================================================================
# 3. PRONOSTIA bearings
# ============================================================================
def _cache_path(tag):
    h = hashlib.md5(tag.encode("utf-8")).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{h}.npz")


def load_bearing_rms(bearing_dir, use_cache=True):
    """Per-file RMS of the (horizontal, vertical) accelerometer pair."""
    cp = _cache_path("rms::" + bearing_dir)
    if use_cache and os.path.exists(cp):
        return np.load(cp)["rms"]

    csvs = sorted(glob.glob(os.path.join(bearing_dir, "acc_*.csv")))
    if not csvs:
        csvs = sorted(glob.glob(os.path.join(bearing_dir, "*.csv")))
    vals = []
    for fp in csvs:
        try:
            df = pd.read_csv(fp, header=None, engine="c")
            if df.shape[1] < 5:                       # some files use ';'
                df = pd.read_csv(fp, header=None, sep=";", engine="c")
            if df.shape[1] >= 6:
                h = pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy(float)
                v = pd.to_numeric(df.iloc[:, 5], errors="coerce").to_numpy(float)
            else:
                h = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
                v = h if df.shape[1] == 1 else pd.to_numeric(
                    df.iloc[:, 1], errors="coerce").to_numpy(float)
            m = np.isfinite(h) & np.isfinite(v)
            if m.sum() == 0:
                continue
            vals.append(float(np.sqrt(np.mean(h[m] ** 2 + v[m] ** 2))))
        except Exception:
            continue
    rms = np.asarray(vals, float)
    if use_cache and rms.size:
        np.savez_compressed(cp, rms=rms)
    return rms


def monotone_hi(rms):
    """RMS -> monotone health indicator (1 = new, 0 = failed). As in v12."""
    rms = np.asarray(rms, float)
    n = len(rms)
    win = max(min(21, n // 4 * 2 + 1), 5)
    rms_s = savgol_filter(rms, win, 3) if n > win else rms
    env = np.maximum.accumulate(rms_s)
    hi = 1.0 - (env - env[0]) / (env[-1] - env[0] + 1e-8)
    return np.clip(hi, 0.0, 1.0)


def estimate_beta(hi, frac=1.0, tau_full=None):
    """Weighted log-log OLS fit of 1 - hi ~ tau^beta.

    frac < 1 restricts the fit to the first `frac` of the *observed* record,
    while tau is still measured against total life (tau_full) when known.
    Returns None if the fit is not identifiable.
    """
    hi = np.asarray(hi, float)
    n = len(hi)
    tau = np.linspace(0.0, 1.0, n) if tau_full is None else np.asarray(tau_full, float)
    keep = slice(0, max(int(round(frac * n)), 5))
    hi_w, tau_w = hi[keep], tau[keep]

    valid = (hi_w > 0.05) & (hi_w < 0.92) & (tau_w > 0.10)
    if valid.sum() < 15:
        valid = (tau_w > 0.05) & (tau_w < 0.95)
    if valid.sum() < 5:
        return None
    lt = np.log(np.maximum(tau_w[valid], 1e-8))
    lh = np.log(np.maximum(1.0 - hi_w[valid], 1e-8))
    try:
        c = np.polyfit(lt, lh, 1, w=tau_w[valid])
    except Exception:
        return None
    b = float(c[0])
    return b if np.isfinite(b) else None


def bearing_condition(name):
    """'Bearing2_1' -> '2'."""
    base = os.path.basename(name)
    return base[len("Bearing")] if base.startswith("Bearing") else "all"


def list_bearings(root=PRONOSTIA_LEARN):
    ds = sorted(glob.glob(os.path.join(root, "Bearing*")))
    return [d for d in ds if os.path.isdir(d)]


def load_bearing_set(root=PRONOSTIA_LEARN, min_cycles=30):
    """{name: {'rms', 'hi', 'beta_raw', 'cond'}}"""
    out = {}
    for d in list_bearings(root):
        name = os.path.basename(d)
        rms = load_bearing_rms(d)
        if rms is None or len(rms) < min_cycles:
            continue
        hi = monotone_hi(rms)
        out[name] = dict(rms=rms, hi=hi, beta_raw=estimate_beta(hi),
                         cond=bearing_condition(name))
    return out


def condition_median_beta(bearings, clip=(1.5, 6.0), exclude=None):
    """Per-operating-condition median beta, clamped. `exclude` enables LOO."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for name, b in bearings.items():
        if exclude is not None and name == exclude:
            continue
        br = b["beta_raw"]
        if br is not None and np.isfinite(br):
            buckets[b["cond"]].append(br)
    return {c: float(np.clip(np.median(v), *clip)) for c, v in buckets.items()}


# ============================================================================
# 4. NASA batteries
# ============================================================================
def load_battery_capacity(cell, root=NASA_BATTERY, eol_frac=0.80):
    """Discharge capacity -> normalised SoH in [0,1] (1 = nominal, 0 = EoL)."""
    mat = sio.loadmat(os.path.join(root, f"{cell}.mat"), simplify_cells=True)
    caps = []
    for cyc in mat[cell]["cycle"]:
        if cyc.get("type") == "discharge":
            try:
                caps.append(float(cyc["data"]["Capacity"]))
            except Exception:
                pass
    caps = np.asarray(caps, float)
    c_nom = caps[0]
    c_eol = eol_frac * c_nom
    return np.clip((caps - c_eol) / (c_nom - c_eol + 1e-8), 0.0, 1.0), caps


def fit_battery_params(capacity, frac=1.0, p0=(3.0, 0.7)):
    """Least-squares fit of (alpha_b, b) in the stretched-exponential model.

    Replaces the hard-coded CELL_KW table in v12. frac < 1 fits on the first
    `frac` of the record only (prospective setting).
    """
    cap = np.asarray(capacity, float)
    n = len(cap)
    tau = np.linspace(0.0, 1.0, n)
    k = max(int(round(frac * n)), 8)
    t_f, c_f = tau[:k], cap[:k]

    def resid(th):
        ab, b = th
        if ab <= 1e-3 or b <= 1e-2:
            return np.full_like(t_f, 1e3)
        return y_battery(t_f, ab, b) - c_f

    try:
        sol = optimize.least_squares(resid, np.asarray(p0, float),
                                     bounds=([1e-3, 1e-2], [50.0, 5.0]))
        ab, b = float(sol.x[0]), float(sol.x[1])
    except Exception:
        ab, b = p0
    pred = y_battery(tau, ab, b)
    ss = float(np.sum((cap - pred) ** 2))
    tot = float(np.sum((cap - cap.mean()) ** 2)) + 1e-12
    return dict(ab=ab, b=b, r2=1.0 - ss / tot, sse=ss, n=n)


# hard-coded values used in the submitted version (kept for reproducibility)
CELL_KW_SUBMITTED = {
    "B0005": dict(ab=3.0, b=0.70),
    "B0006": dict(ab=2.5, b=0.72),
    "B0007": dict(ab=2.8, b=0.68),
    "B0018": dict(ab=3.5, b=0.65),
}
BATTERY_CELLS = list(CELL_KW_SUBMITTED)


# ============================================================================
# 5. windowing / dataset construction
# ============================================================================
def build_dataset(signal, label_fns, win, split=0.7, extra="bearing",
                  tau_full=None):
    """Sliding-window dataset with one target vector per label function.

    signal    : 1-D health indicator / normalised capacity
    label_fns : {name: callable(tau_array) -> target_array}
    extra     : 'bearing' -> [value, diff, tau]
                'battery' -> [value, diff, cum|diff|, tau]
    returns dict with Xtr/Xte, '<name>_tr'/'<name>_te', tau_tr/tau_te,
    y_obs_te (the measured signal, i.e. the evaluation target used in v12).
    """
    sig = np.asarray(signal, float)
    n = len(sig)
    tau = np.linspace(0.0, 1.0, n) if tau_full is None else np.asarray(tau_full, float)

    X, tc, obs = [], [], []
    for i in range(win, n):
        w = sig[i - win:i]
        dc = np.diff(w, prepend=w[0])
        tw = np.linspace(tau[i - win], tau[i], win)
        if extra == "battery":
            cum = np.cumsum(np.abs(dc))
            cum = (cum - cum.min()) / (cum.max() - cum.min() + 1e-8)
            feats = np.column_stack([w, dc, cum, tw])
        else:
            feats = np.column_stack([w, dc, tw])
        X.append(feats.astype(np.float32))
        tc.append(tau[i])
        obs.append(sig[i])

    X = np.stack(X)
    tc = np.asarray(tc, float)
    obs = np.asarray(obs, np.float32)
    sp = int(split * len(X))

    ds = dict(Xtr=X[:sp], Xte=X[sp:],
              tau_tr=tc[:sp], tau_te=tc[sp:],
              y_obs_tr=obs[:sp], y_obs_te=obs[sp:],
              n_feat=X.shape[2], split_index=sp, n_total=len(X))
    for nm, fn in label_fns.items():
        tgt = np.asarray(fn(tc), np.float32)
        ds[f"{nm}_tr"] = tgt[:sp]
        ds[f"{nm}_te"] = tgt[sp:]
    return ds


def standard_label_fns(kind, tau_grid=TAU_FINE, rmax=0.8, pw_variant="paper",
                       sigma2=None, **phys_kw):
    """The four label families compared in the paper, as callables of tau.

    Also returns the (tau_grid, g_grid) pairs needed for inverse-label eval.
    """
    y_func = PHYS[kind]
    g_fisher = fisher_label(y_func, tau_grid, sigma2=sigma2, **phys_kw)
    y_star = y_func(tau_grid, **phys_kw)

    fns = {
        "linear": lambda t: y_linear(t),
        "pwlinear": lambda t: pw_linear(t, rmax=rmax, variant=pw_variant),
        "fisher": lambda t: np.interp(t, tau_grid, g_fisher),
        "physics": lambda t: y_func(np.asarray(t, float), **phys_kw),
    }
    grids = {
        "linear": y_linear(tau_grid),
        "pwlinear": pw_linear(tau_grid, rmax=rmax, variant=pw_variant),
        "fisher": g_fisher,
        "physics": y_star,
    }
    return fns, grids


# ============================================================================
# 6. models
# ============================================================================
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
from torch.utils.data import DataLoader, TensorDataset          # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Output head.
#
# Every model in notebook v12 (and hence the submitted paper) ends in nn.Sigmoid.
# That is fine when the targets are spread over [0,1], as they are for the linear
# label (10% of targets above 0.9). It is NOT fine for a physics label: with
# beta = 5, 63% of the targets sit above 0.9, i.e. in the saturated tail of the
# sigmoid where gradients vanish. Any comparison between the two labels then
# confounds label design with an optimisation artefact of the head.
#
# FL_HEAD=identity swaps the sigmoid for an unconstrained linear output so the
# comparison is head-neutral. FL_HEAD=sigmoid (default) reproduces v12.
# ---------------------------------------------------------------------------
HEAD = os.environ.get("FL_HEAD", "sigmoid").lower()


def out_act():
    if HEAD == "identity":
        return nn.Identity()
    if HEAD == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"FL_HEAD must be sigmoid|identity, got {HEAD!r}")


class LSTMNet(nn.Module):
    def __init__(self, nf=3, h=48, head=24):
        super().__init__()
        self.lstm = nn.LSTM(nf, h, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(h, head), nn.ReLU(),
                                nn.Linear(head, 1), out_act())

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(o[:, -1, :]).squeeze(1)


class CNNNet(nn.Module):
    def __init__(self, nf=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(nf, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4))
        self.fc = nn.Sequential(nn.Linear(256, 32), nn.ReLU(),
                                nn.Linear(32, 1), out_act())

    def forward(self, x):
        return self.fc(self.conv(x.permute(0, 2, 1)).flatten(1)).squeeze(1)


class AttnNet(nn.Module):
    """Self-attention encoder (R1-3 / R2-3): learned positional embedding +
    2 TransformerEncoder layers + attention pooling."""

    def __init__(self, nf=3, d=64, nhead=4, nlayers=2, maxlen=64):
        super().__init__()
        self.proj = nn.Linear(nf, d)
        self.pos = nn.Parameter(torch.zeros(1, maxlen, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, nhead, dim_feedforward=4 * d,
                                           dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.attn_pool = nn.Linear(d, 1)
        self.fc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(),
                                nn.Linear(32, 1), out_act())

    def forward(self, x):
        z = self.proj(x) + self.pos[:, : x.shape[1], :]
        z = self.enc(z)
        w = torch.softmax(self.attn_pool(z), dim=1)
        return self.fc((z * w).sum(1)).squeeze(1)


class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dil):
        super().__init__()
        pad = (k - 1) * dil
        self.pad = pad
        self.c1 = nn.Conv1d(cin, cout, k, dilation=dil)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=dil)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.1)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        r = x if self.down is None else self.down(x)
        z = self.drop(self.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        z = self.drop(self.relu(self.c2(nn.functional.pad(z, (self.pad, 0)))))
        return self.relu(z + r)


class TCNNet(nn.Module):
    """Dilated causal temporal convolutional network (R1-3 / R2-3)."""

    def __init__(self, nf=3, ch=(32, 32, 64), k=3):
        super().__init__()
        blocks, cin = [], nf
        for i, c in enumerate(ch):
            blocks.append(_TCNBlock(cin, c, k, 2 ** i))
            cin = c
        self.tcn = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Linear(cin, 32), nn.ReLU(),
                                nn.Linear(32, 1), out_act())

    def forward(self, x):
        z = self.tcn(x.permute(0, 2, 1))
        return self.fc(z[:, :, -1]).squeeze(1)


ARCHS = {"lstm": LSTMNet, "cnn": CNNNet, "attn": AttnNet, "tcn": TCNNet}


def make_net(arch, n_feat):
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; have {list(ARCHS)}")
    return ARCHS[arch](nf=n_feat).to(DEVICE)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_net(Xtr, ytr, arch="lstm", seed=42, epochs=60, bs=32, lr=5e-4,
              wd=1e-4, physics_loss=None, lam=0.0, tau_tr=None, threads=None):
    """Plain MSE training (or MSE + physics residual when physics_loss given).

    physics_loss : callable(pred, tau_batch) -> scalar tensor. Used for the
                   PINN baseline (R1-6); lam weights it.
    """
    if threads:
        torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xt = torch.tensor(np.asarray(Xtr, np.float32))
    yt = torch.tensor(np.asarray(ytr, np.float32))
    if physics_loss is not None:
        tt = torch.tensor(np.asarray(tau_tr, np.float32))
        dl = DataLoader(TensorDataset(Xt, yt, tt), bs, shuffle=True)
    else:
        dl = DataLoader(TensorDataset(Xt, yt), bs, shuffle=True)

    net = make_net(arch, Xt.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    mse = nn.MSELoss()

    for _ in range(epochs):
        net.train()
        for batch in dl:
            opt.zero_grad()
            if physics_loss is not None:
                xb, yb, tb = batch
                p = net(xb.to(DEVICE))
                loss = mse(p, yb.to(DEVICE)) + lam * physics_loss(p, tb.to(DEVICE))
            else:
                xb, yb = batch
                loss = mse(net(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            opt.step()
        sch.step()
    return net


@torch.no_grad()
def predict(net, X, bs=4096):
    net.eval()
    out = []
    Xt = torch.tensor(np.asarray(X, np.float32))
    for i in range(0, len(Xt), bs):
        out.append(net(Xt[i:i + bs].to(DEVICE)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate(net, ds, label_name, grids, tau_grid=TAU_FINE):
    """Both evaluation protocols, side by side.

    label_space : RMSE of the prediction against the *measured* signal
                  (y_obs_te). This is what v12 / the submitted paper report.
    tau_space   : RMSE after mapping the prediction back through the inverse
                  of the label it was trained on. Label-invariant, so it is a
                  fair comparison between different labels, and it is the
                  quantity a practitioner cares about (normalised RUL error).
    """
    p = predict(net, ds["Xte"])
    tau_hat = invert_label(p, grids[label_name], tau_grid)
    rul_hat = 1.0 - tau_hat
    rul_true = 1.0 - ds["tau_te"]
    return dict(
        rmse_label=rmse(p, ds["y_obs_te"]),
        rmse_own_target=rmse(p, ds[f"{label_name}_te"]),
        rmse_tau=rmse(tau_hat, ds["tau_te"]),
        mae_tau=mae(tau_hat, ds["tau_te"]),
        rmse_rul=rmse(rul_hat, rul_true),
        pred=p, tau_hat=tau_hat,
    )


def improvement(base, new):
    """% reduction of `new` relative to `base` (positive = better)."""
    base, new = float(base), float(new)
    return (base - new) / (base + 1e-12) * 100.0


# ============================================================================
# 7. small helpers for scripts
# ============================================================================
def save_json(obj, name):
    import json

    def _d(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path = os.path.join(RESULT_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_d)
    return path


def save_csv(df, name):
    path = os.path.join(RESULT_DIR, name)
    df.to_csv(path, index=False)
    return path


def banner(txt, ch="=", w=78):
    print(ch * w)
    print(txt)
    print(ch * w, flush=True)


if __name__ == "__main__":
    banner("fisher_lab self-test")
    print(f"device={DEVICE}  torch_threads={torch.get_num_threads()}")
    print(f"Prop.1  beta=3 -> {delta_powerlaw(3):.4f}   beta=5 -> {delta_powerlaw(5):.4f}")
    for b in (1.5, 3.0, 6.0):
        print(f"  beta={b:>4}  CVI={compute_CVI(y_power, TAU, beta=b):.3f}  "
              f"Delta={delta_powerlaw(b):.4f}")
    g = fisher_label(y_power, TAU_FINE, beta=3.0)
    print(f"  g*(0)={g[0]:.4f}  g*(1)={g[-1]:.4f}  (should be 1, 0)")
    ti = invert_label(g, g, TAU_FINE)
    print(f"  inverse-label round-trip max err = {np.abs(ti - TAU_FINE).max():.2e}")
    print(f"  PW-linear == linear for tau >= {pw_linear_breakpoint(0.8):.2f}")
