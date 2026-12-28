"""
V33 -- the model-quality scalar eps of equation (20) measured on training engines held out
from training, so that the horizon can be set without any error measured on the test engines.

Section 7.3 reads eps from the errors of the sweep on the test engines. Here, for each seed, a
fifth of the training engines of the subset is drawn at random and held out; the LSTM of
Table 6 (the same windows, network, schedule and seed) is trained on the other four fifths at
each calibration horizon, 90, 110, 125, 145 and 175 cycles; and every held-out engine is
predicted at every cycle from its first full window to failure. Scaling statistics and the
choice of channels come from the four fifths alone. The same models also predict the test
engines, so that eps measured on held-out engines can be set beside eps measured on the test
engines for the same models; the calibration itself (v34) reads the held-out engines only.

Writes, for subset FD:
    results/v33_<FD>_split.csv      seed, unit, held_out, life
    results/v33_<FD>_val.csv.gz     seed, rmax, unit, rul, pred      every window, held-out engines
    results/v33_<FD>_test.csv       seed, rmax, unit, rul_true, pred the test engines
    results/v33_<FD>_runs.csv       seed, rmax, n_fit, n_val, val_rmse, test_rmse, secs

usage:  python v33_val_epsilon.py --fd FD001 [--rmax 90,110,125,145,175] [--seeds 42,7,13]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl

ap = argparse.ArgumentParser()
ap.add_argument("--fd", default="FD001")
ap.add_argument("--rmax", default="90,110,125,145,175")
ap.add_argument("--seeds", default="42,7,13")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default=fl.RESULT_DIR)
args = ap.parse_args()

FD = args.fd
RMAXES = [float(x) for x in args.rmax.split(",")]
SEEDS = [int(s) for s in args.seeds.split(",")]
WIN = 30
HOLD = 0.2
os.makedirs(args.out, exist_ok=True)


def path(name):
    return os.path.join(args.out, "v33_%s_%s" % (FD, name))


def windows(df, cols):
    """Every window of every engine, as v16 builds them, with the RUL at its end."""
    X, R, U = [], [], []
    for u, g in df.groupby("unit"):
        v = g[cols].to_numpy(np.float32)
        n = len(v)
        if n >= WIN:
            X.append(np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]))
            R.append(np.arange(n - WIN, -1, -1, dtype=float))
            U.append(np.full(n - WIN + 1, u))
    return np.concatenate(X), np.concatenate(R), np.concatenate(U)


fl.banner("V33 eps on held-out training engines, C-MAPSS %s  R_max=%s seeds=%s epochs=%d "
          "threads=%d" % (FD, RMAXES, SEEDS, args.epochs, args.threads))
tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
life = tr.groupby("unit").cycle.max()
units_all = np.sort(tr.unit.unique())

done = set()
if os.path.exists(path("runs.csv")):
    r = pd.read_csv(path("runs.csv"))
    done = set(zip(r.seed, r.rmax))
    print("resuming: %d runs" % len(done), flush=True)

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    held = np.sort(rng.choice(units_all, int(round(HOLD * len(units_all))), replace=False))
    split = pd.DataFrame(dict(seed=seed, unit=units_all, held_out=np.isin(units_all, held),
                              life=life.loc[units_all].to_numpy()))
    old = pd.read_csv(path("split.csv")) if os.path.exists(path("split.csv")) else None
    if old is None or seed not in set(old.seed):
        split.to_csv(path("split.csv"), mode="a", header=old is None, index=False)
    fit_df, val_df = tr[~tr.unit.isin(held)], tr[tr.unit.isin(held)]
    cols = cm.informative_sensors(fit_df)
    fitn, valn, ten = cm.normalise(fit_df, [val_df, te], cols)
    Xf, Rf, _ = windows(fitn, cols)
    Xv, Rv, Uv = windows(valn, cols)
    Xte, _, units = cm.build_test(ten, cols, WIN)
    print("seed %d: %d engines held out, %d training windows, %d held-out windows"
          % (seed, len(held), len(Xf), len(Xv)), flush=True)

    for rmax in RMAXES:
        if (seed, rmax) in done:
            continue
        ts = time.time()
        ytr = (np.minimum(Rf, rmax) / rmax).astype(np.float32)
        net = fl.train_net(Xf, ytr, arch="lstm", seed=seed, epochs=args.epochs,
                           threads=args.threads)
        pv = np.clip(fl.predict(net, Xv) * rmax, 0.0, None)
        pt = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
        pd.DataFrame(dict(seed=seed, rmax=rmax, unit=Uv, rul=Rv, pred=pv)).to_csv(
            path("val.csv.gz"), mode="a", header=not os.path.exists(path("val.csv.gz")),
            index=False, float_format="%.4f", compression="gzip")
        pd.DataFrame(dict(seed=seed, rmax=rmax, unit=units, rul_true=rul_true, pred=pt)).to_csv(
            path("test.csv"), mode="a", header=not os.path.exists(path("test.csv")),
            index=False, float_format="%.4f")
        row = dict(seed=seed, rmax=rmax, n_fit=len(Xf), n_val=len(Xv),
                   val_rmse=fl.rmse(pv, Rv), test_rmse=fl.rmse(pt, rul_true),
                   secs=round(time.time() - ts, 1))
        pd.DataFrame([row]).to_csv(path("runs.csv"), mode="a",
                                   header=not os.path.exists(path("runs.csv")), index=False)
        print("  seed %-3d R_max=%5.0f  held-out RMSE %6.2f (every window)  test RMSE %6.2f  "
              "(%.0fs)" % (seed, rmax, row["val_rmse"], row["test_rmse"], row["secs"]),
              flush=True)

print("done", flush=True)
