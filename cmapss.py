"""
cmapss.py — C-MAPSS loader and label construction for the MSSP revision.

Why C-MAPSS. Every defect that made PRONOSTIA/NASA unable to test the paper's claim
is absent here:
  * 100 training engines (vs 5-11 bearings), so cross-unit transfer actually works and
    models beat a no-skill predictor by a wide margin -- there is real signal to modulate.
  * Features are raw sensors; the evaluation target is the official remaining cycles in
    RUL_FDxxx.txt. The target is not derived from the label, so no circularity.
  * Test engines are truncated at an unknown point and the ground truth is held out, so
    normalised time cannot leak into the features.

Mapping the framework onto the standard task. The paper's labels live in normalised
health g(tau), tau = t/T, but T is unknown for a test engine. Limitation (vi) of the
manuscript notes that a mapping back to the time domain is needed. It is available in
closed form: having observed t cycles and predicted tau_hat,
        RUL_hat = t * (1 - tau_hat) / tau_hat
which needs only the elapsed cycles, never T. Evaluation is then in cycles, the unit the
whole C-MAPSS literature reports.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import fisher_lab as fl

CMAPSS_DIR = os.path.join(fl.DATA_ROOT, "CMAPSSData")
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load_raw(fd="FD001", split="train"):
    p = os.path.join(CMAPSS_DIR, f"{split}_{fd}.txt")
    df = pd.read_csv(p, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, :len(COLS)]
    df.columns = COLS
    return df


def load_rul(fd="FD001"):
    p = os.path.join(CMAPSS_DIR, f"RUL_{fd}.txt")
    return pd.read_csv(p, sep=r"\s+", header=None).iloc[:, 0].to_numpy(float)


def informative_sensors(train_df, tol=1e-6):
    """Drop constant / near-constant channels, as is standard on C-MAPSS."""
    cand = [c for c in train_df.columns if c.startswith("s") or c.startswith("op")]
    keep = [c for c in cand if float(train_df[c].std()) > tol]
    return keep


def normalise(train_df, other_dfs, cols):
    """Min-max scaling with statistics taken from the TRAINING split only."""
    lo = train_df[cols].min()
    hi = train_df[cols].max()
    rng = (hi - lo).replace(0, 1.0)
    out = []
    for d in [train_df] + list(other_dfs):
        d = d.copy()
        d[cols] = (d[cols] - lo) / rng
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# empirical degradation curve  ->  physics fit  ->  CVI
# ---------------------------------------------------------------------------
def health_indicator(train_df, cols, n_grid=200):
    """Data-driven mean degradation curve y*(tau).

    Projects the sensors onto the direction that best predicts normalised time on the
    training engines (a supervised 1-D health indicator), rescales each engine's
    trajectory to [1, 0], and averages over engines on a common tau grid.
    """
    d = train_df.copy()
    T = d.groupby("unit")["cycle"].transform("max")
    d["tau"] = d["cycle"] / T

    X = d[cols].to_numpy(float)
    X = np.column_stack([X, np.ones(len(X))])
    w, *_ = np.linalg.lstsq(X, d["tau"].to_numpy(float), rcond=None)
    d["hi_raw"] = X @ w                       # increases with tau

    grid = np.linspace(0.0, 1.0, n_grid)
    curves = []
    for _, g in d.groupby("unit"):
        v = g["hi_raw"].to_numpy(float)
        t = g["tau"].to_numpy(float)
        if v.max() - v.min() < 1e-9:
            continue
        h = 1.0 - (v - v.min()) / (v.max() - v.min())     # 1 = new, 0 = failed
        curves.append(np.interp(grid, t, h))
    mean_curve = np.mean(np.stack(curves), axis=0)
    mean_curve = np.clip(mean_curve, 0.0, 1.0)
    return grid, mean_curve, np.stack(curves)


def fit_exponential(grid, curve, lo=0.05, hi=6.0, n=400):
    """Fit y_exp(tau, alpha) to the mean degradation curve (the paper's turbofan model)."""
    a = np.linspace(lo, hi, n)
    sse = [float(np.sum((fl.y_exp(grid, x) - curve) ** 2)) for x in a]
    best = float(a[int(np.argmin(sse))])
    pred = fl.y_exp(grid, best)
    ss = float(np.sum((curve - pred) ** 2))
    tot = float(np.sum((curve - curve.mean()) ** 2)) + 1e-12
    return dict(alpha=best, sse=ss, r2=1.0 - ss / tot)


# ---------------------------------------------------------------------------
# windowed datasets
# ---------------------------------------------------------------------------
def build_train(train_df, cols, label_fn, win=30):
    """All windows of every training engine, with the label evaluated at window end."""
    X, y, tau = [], [], []
    for _, g in train_df.groupby("unit"):
        v = g[cols].to_numpy(np.float32)
        n = len(v)
        if n < win:
            continue
        t = np.arange(1, n + 1) / n
        for i in range(win, n + 1):
            X.append(v[i - win:i])
            tau.append(t[i - 1])
    tau = np.asarray(tau, float)
    return np.stack(X), np.asarray(label_fn(tau), np.float32), tau


def build_test(test_df, cols, win=30):
    """One window per test engine: the LAST `win` cycles before truncation."""
    X, elapsed, units = [], [], []
    for u, g in test_df.groupby("unit"):
        v = g[cols].to_numpy(np.float32)
        n = len(v)
        if n < win:
            v = np.vstack([np.repeat(v[:1], win - n, axis=0), v])
            n = win
        X.append(v[-win:])
        elapsed.append(len(g))
        units.append(u)
    return np.stack(X), np.asarray(elapsed, float), np.asarray(units)


# ---------------------------------------------------------------------------
# label -> RUL in cycles
# ---------------------------------------------------------------------------
def rul_from_tau(tau_hat, elapsed, rul_cap=125.0, tau_floor=0.02):
    """RUL = t (1 - tau) / tau, capped as is conventional on C-MAPSS."""
    th = np.clip(np.asarray(tau_hat, float), tau_floor, 1.0)
    rul = np.asarray(elapsed, float) * (1.0 - th) / th
    return np.clip(rul, 0.0, rul_cap)


def cmapss_score(pred, true):
    """The official asymmetric C-MAPSS score (late predictions penalised harder)."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0,
                                 np.exp(d / 10.0) - 1.0)))


def blend_label(alpha, gamma, kind="exp"):
    """g_gamma = (1-gamma)(1-tau) + gamma * y*(tau) on the fl.TAU_FINE grid."""
    ys = fl.y_exp(fl.TAU_FINE, alpha) if kind == "exp" else fl.y_power(fl.TAU_FINE, alpha)
    g = (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * ys
    fn = lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g)
    return fn, g


if __name__ == "__main__":
    fl.banner("cmapss self-test")
    for fd in ["FD001", "FD004"]:
        tr = load_raw(fd, "train")
        te = load_raw(fd, "test")
        rul = load_rul(fd)
        cols = informative_sensors(tr)
        lives = tr.groupby("unit")["cycle"].max()
        print(f"\n{fd}: {tr.unit.nunique()} train engines, {te.unit.nunique()} test, "
              f"{len(cols)} informative channels")
        print(f"   train life: min {lives.min()} median {int(lives.median())} max {lives.max()}")
        print(f"   test RUL   : min {rul.min():.0f} mean {rul.mean():.1f} "
              f"max {rul.max():.0f}   std {rul.std():.1f}")
        print(f"   no-skill (predict train-mean capped RUL) RMSE = "
              f"{fl.rmse(np.full_like(rul, np.clip(rul, 0, 125).mean()), rul):.2f} cycles")
        trn, ten = normalise(tr, [te], cols)
        grid, curve, curves = health_indicator(trn, cols)
        fit = fit_exponential(grid, curve)
        cvi = fl.compute_CVI(fl.y_exp, fl.TAU, alpha=fit["alpha"])
        print(f"   fitted degradation: alpha={fit['alpha']:.3f}  R2={fit['r2']:.4f}  "
              f"CVI={cvi:.3f}")
        print(f"   paper Table 2 predicts: FD001 alpha 0.3-0.8 CVI 0.17-0.44 (Minimal); "
              f"FD004 alpha 0.5-1.5 CVI 0.28-0.80 (Moderate)")
