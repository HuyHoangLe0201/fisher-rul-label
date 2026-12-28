"""
V34 -- the horizon of equation (20) with eps measured on held-out training engines (v33)
instead of on the test engines.

For each subset, seed and calibration horizon h, v33 trained the LSTM of Table 6 on four
fifths of the training engines and predicted every window of the fifth held out. Section 7.3
computes, on the test engines, est = sqrt(RMSE^2 - floor^2) and eps = est / h, where the floor
is the error of a perfect predictor capped at h. The same is computed here on the held-out
engines; what changes is only where they are scored. The scoring rule was fixed before the
runs were read (results/v34_preregistration.txt):

  matched   [primary] each held-out engine is scored at the remaining lives at which the test
            engines are scored: for every test engine j with remaining life r_j, the window of
            each held-out engine that ends r_j cycles before its failure, where it has one.
            The scoring points then follow the distribution of remaining life that (20) takes,
            and no error measured on a test engine enters.
  every     every window of every held-out engine, from the first full window to failure.
  subcap    the windows whose remaining life is at most h, where the floor is zero.

eps is computed per seed and averaged over the three seeds; (20) is solved with it and with the
remaining life of the test engines, as Section 7.3 solves it, at each calibration horizon, and
the range is reported with its midpoint rounded to a whole cycle. For comparison the script
repeats Section 7.3's calibration on the test engines, from the sweep of Table 6 (v16) and
from the test predictions of the same four-fifths models (v33), and, for the procedure with no
input from the test labels at all, solves (20) with the distribution of remaining life
estimated from the training lifetimes as v30 does, eps then measured at the points of that
distribution.

Reads results/v33/<kernel>/v33_<FD>_{val.csv.gz,test.csv,split.csv,runs.csv} (the Kaggle
CPU kernels) or results/v33_<FD>_* (a local run), and results/v16_<FD>_runs.csv.
Writes results/v34_horizons.csv and results/v34_eps.csv.

usage:  python v34_horizon_validation.py
"""
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import cmapss as cm
import fisher_lab as fl

RES = fl.RESULT_DIR
FDS = ("FD001", "FD003", "FD002", "FD004")
CAL = (90.0, 110.0, 125.0, 145.0, 175.0)
WIN = 30


def read(fd, name, **kw):
    parts = sorted(glob.glob(os.path.join(RES, "v33", "*", "v33_%s_%s" % (fd, name))))
    local = os.path.join(RES, "v33_%s_%s" % (fd, name))
    if os.path.exists(local):
        parts.append(local)
    if not parts:
        return None
    d = pd.concat([pd.read_csv(p, **kw) for p in parts], ignore_index=True)
    return d.drop_duplicates()


def solve(eps, dist):
    """Equation (20): eps^2 x = E[(R - x)_+], R distributed as `dist`."""
    g = lambda x: eps ** 2 * x - float(np.mean(np.maximum(dist - x, 0.0)))
    return brentq(g, 1.0, 4.0 * float(dist.max()) + 10.0)


def eps_of(pred, rul, h):
    """Section 7.3's decomposition on a set of scoring points."""
    mse = float(np.mean((pred - rul) ** 2))
    floor2 = float(np.mean((rul - np.minimum(rul, h)) ** 2))
    return math.sqrt(max(mse - floor2, 0.0)) / h


def labelfree(fd):
    """v30's distribution of remaining life from the training lifetimes, conditioned on the
    number of cycles each test engine has been observed for (an input, not a label)."""
    life = cm.load_raw(fd, "train").groupby("unit").cycle.max().to_numpy(float)
    seen = cm.load_raw(fd, "test").groupby("unit").cycle.max().to_numpy(float)
    out = []
    for t in seen:
        r = life[life > t] - t
        if len(r) == 0:
            r = np.array([1.0])
        out.append(np.repeat(r, 4000 // len(r) + 1)[:4000])
    return np.concatenate(out)


def matched_points(val, dist, step=1):
    """Rows of `val` (one seed, one horizon) at the remaining lives in `dist`: for each value r
    in dist, every held-out engine's window ending r cycles before failure, where it exists."""
    want = pd.Series(np.round(dist).astype(int)).value_counts()
    v = val.assign(r=val.rul.round().astype(int))
    v = v[v.r.isin(want.index)]
    w = want.reindex(v.r).to_numpy(float)
    return v.pred.to_numpy(float), v.rul.to_numpy(float), w


def eps_weighted(pred, rul, w, h):
    mse = float(np.average((pred - rul) ** 2, weights=w))
    floor2 = float(np.average((rul - np.minimum(rul, h)) ** 2, weights=w))
    return math.sqrt(max(mse - floor2, 0.0)) / h


def main():
    rows, erows = [], []
    for fd in FDS:
        val = read(fd, "val.csv.gz")
        test = read(fd, "test.csv")
        if val is None:
            print("%s: no v33 output yet" % fd)
            continue
        rul_test = np.asarray(cm.load_rul(fd), float)
        lf = labelfree(fd)
        sweep = pd.read_csv(os.path.join(RES, "v16_%s_runs.csv" % fd))
        sweep = sweep[sweep.rmax < 1e5].groupby("rmax").rmse_cycles.mean()
        seeds = sorted(val.seed.unique())
        hs = [h for h in CAL if h in set(val.rmax)]
        print("\n%s: seeds %s, calibration horizons %s, %d held-out windows per run"
              % (fd, seeds, hs, len(val[(val.seed == seeds[0]) & (val.rmax == hs[0])])))
        res = {}
        for h in hs:
            e = {"matched": [], "every": [], "subcap": [], "labelfree": [], "test45": []}
            for s in seeds:
                v = val[(val.seed == s) & (val.rmax == h)]
                p, r, w = matched_points(v, rul_test)
                e["matched"].append(eps_weighted(p, r, w, h))
                e["every"].append(eps_of(v.pred.to_numpy(float), v.rul.to_numpy(float), h))
                sc = v[v.rul <= h]
                e["subcap"].append(eps_of(sc.pred.to_numpy(float), sc.rul.to_numpy(float), h))
                p2, r2, w2 = matched_points(v, lf)
                e["labelfree"].append(eps_weighted(p2, r2, w2, h))
                t = test[(test.seed == s) & (test.rmax == h)] if test is not None else None
                if t is not None and len(t):
                    e["test45"].append(eps_of(t.pred.to_numpy(float), t.rul_true.to_numpy(float), h))
            # Section 7.3: eps from the seed-mean error of the full-data sweep on the test engines
            f0 = math.sqrt(np.mean((rul_test - np.minimum(rul_test, h)) ** 2))
            e_sweep = math.sqrt(max(sweep[h] ** 2 - f0 ** 2, 0.0)) / h if h in sweep.index else np.nan
            res[h] = {k: float(np.mean(x)) if x else np.nan for k, x in e.items()}
            res[h]["sweep"] = e_sweep
            erows.append(dict(fd=fd, rmax=h, n_seeds=len(seeds), **res[h]))
            print("  h=%3.0f  eps: held-out matched %.4f | every window %.4f | sub-cap %.4f | "
                  "test, same models %.4f | test, sweep (Section 7.3) %.4f"
                  % (h, res[h]["matched"], res[h]["every"], res[h]["subcap"], res[h]["test45"],
                     e_sweep))

        def horizons(key, dist):
            xs = [solve(res[h][key], dist) for h in hs if res[h][key] > 0]
            lo, hi = math.floor(min(xs)), math.ceil(max(xs))
            return lo, hi, math.floor((lo + hi) / 2 + 0.5), xs

        for key, dist, lab in (("matched", rul_test, "held-out engines, matched [primary]"),
                               ("every", rul_test, "held-out engines, every window"),
                               ("subcap", rul_test, "held-out engines, sub-cap windows"),
                               ("test45", rul_test, "test engines, same four-fifths models"),
                               ("sweep", rul_test, "test engines, sweep (Section 7.3)"),
                               ("labelfree", lf, "held-out engines, no test label at all")):
            lo, hi, mid, xs = horizons(key, dist)
            err = (float(np.interp(mid, sweep.index, sweep.values))
                   if sweep.index.min() <= mid <= sweep.index.max() else np.nan)
            rows.append(dict(fd=fd, eps_from=key, lo=lo, hi=hi, mid=mid, swept_interp=err,
                             best=float(sweep.min()), best_h=float(sweep.idxmin()),
                             conv=float(sweep.get(125.0, np.nan)),
                             each=" ".join("%.1f" % x for x in xs)))
            print("  %-42s %3d-%3d, midpoint %3d | swept error there %s | best %.2f at %.0f, "
                  "convention %.2f" % (lab, lo, hi, mid,
                                       "beyond the sweep" if np.isnan(err) else "%.2f" % err,
                                       sweep.min(), sweep.idxmin(), sweep.get(125.0, np.nan)))
    pd.DataFrame(erows).to_csv(os.path.join(RES, "v34_eps.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "v34_horizons.csv"), index=False)


if __name__ == "__main__":
    main()
