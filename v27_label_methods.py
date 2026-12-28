"""
V27 -- published label-design methods against the derived horizon (round 2, R4.4).

Reviewer 4 asks for a comparison with existing label-design methods for RUL. On C-MAPSS the
target the literature designs is the piecewise-linear one, and what is designed is where it
stops being flat: a fixed horizon chosen by convention (Heimes 2008, 125 cycles), or a
horizon detected from the data for each subset (Asif et al. 2022). This runs them under
exactly the protocol of v16 (same LSTM, features, window, seeds and evaluation), so each row
is comparable with every cell of Table 6.

  asif      Asif et al. (2022), IEEE Access 10, 95425-95440, doi 10.1109/ACCESS.2022.3203406.
            Their Algorithm 1 detects the onset of degradation on each training engine and
            takes the minimum over the subset as its initial RUL. The values they report are
            used as published, 78, 103, 79 and 87 cycles for FD001-FD004, rather than
            re-derived: a re-implementation of the detector from the paper's description
            returned 24-25 cycles on every subset, so the detector depends on preprocessing
            the paper does not fully specify, and only the published values are certainly
            theirs.
  derived   The horizon of Section 6.3, at the midpoint of the range the condition returns:
            121 (FD001) and 143 (FD004). For FD002 and FD003 the midpoints, 145 and 125, are
            cells of the v16 sweep and are not rerun.

The convention (125) and the measured optimum are cells of the v16 sweep as well.

usage:  python v27_label_methods.py FD001 [methods] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl

FD = sys.argv[1] if len(sys.argv) > 1 else "FD001"
METHODS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["asif", "derived"]
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 13]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
WIN = 30
HORIZON = {"asif": {"FD001": 78.0, "FD002": 103.0, "FD003": 79.0, "FD004": 87.0},
           "derived": {"FD001": 121.0, "FD004": 143.0}}
OUT = os.path.join(fl.RESULT_DIR, "v27_%s_runs.csv" % FD)

fl.banner("V27 C-MAPSS %s label methods %s seeds=%s epochs=%s" % (FD, METHODS, SEEDS, EPOCHS))

tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)
ns = fl.rmse(np.full_like(rul_true, np.clip(rul_true, 0, 125).mean()), rul_true)

eng, rul_eng = [], []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32)
    n = len(v)
    if n >= WIN:
        eng.append(np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]))
        rul_eng.append(np.arange(n - WIN, -1, -1, dtype=float))
Xtr = np.concatenate(eng)
rul_all = np.concatenate(rul_eng)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.method, p.seed))

for method in METHODS:
    if FD not in HORIZON[method]:
        continue
    rmax = HORIZON[method][FD]
    ytr = (np.minimum(rul_all, rmax) / rmax).astype(np.float32)
    for seed in SEEDS:
        if (method, seed) in done:
            continue
        t0 = time.time()
        net = fl.train_net(Xtr, ytr, arch="lstm", seed=seed, epochs=EPOCHS, threads=6)
        pred = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
        r = fl.rmse(pred, rul_true)
        row = dict(fd=FD, method=method, rmax=rmax, seed=seed, rmse_cycles=r,
                   score=cm.cmapss_score(pred, rul_true), noskill=ns,
                   secs=round(time.time() - t0, 1))
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT),
                                   index=False)
        print("  %-8s R_max=%6.1f seed=%-3d RMSE=%7.2f  (%.0fs)"
              % (method, rmax, seed, r, row["secs"]), flush=True)

if os.path.exists(OUT):
    d = pd.read_csv(OUT)
    print(d.groupby(["method", "rmax"]).rmse_cycles.agg(["mean", "std", "count"]).round(2))
