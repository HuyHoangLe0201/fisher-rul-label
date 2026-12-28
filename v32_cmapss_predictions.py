"""
V32 -- the LSTM of Table 6 rerun at chosen horizons with the prediction for every test engine
recorded, so that differences between horizons can be resampled by engine.

v16 (the sweep of Table 6) and v27 (the detected thresholds and the horizon of (20)) record
only the error of each run. This script repeats their protocol exactly -- the same windows,
scaling, network, seeds, schedule and thread count -- and records each engine's prediction
as well. Each run is compared with the run of v16 or v27 it repeats, and the difference is
printed, so that the predictions can be confirmed to belong to the runs the tables report.

Writes
    results/v32_<FD>_runs.csv          fd, rmax, seed, rmse_cycles, score, ref_rmse, secs
    results/v32_<FD>_predictions.csv   fd, rmax, seed, unit, rul_true, pred

usage:  python v32_cmapss_predictions.py FD001 125,250 [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl

FD = sys.argv[1] if len(sys.argv) > 1 else "FD001"
RMAXES = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [125.0]
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 13]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
WIN = 30
OUT = os.path.join(fl.RESULT_DIR, f"v32_{FD}_runs.csv")
OUT_PRED = os.path.join(fl.RESULT_DIR, f"v32_{FD}_predictions.csv")

fl.banner(f"V32 C-MAPSS {FD} LSTM with per-engine predictions  R_max={RMAXES} "
          f"seeds={SEEDS} epochs={EPOCHS}")


def reference():
    """The error of the v16 or v27 run each (rmax, seed) repeats."""
    ref = {}
    for name in (f"v16_{FD}_runs.csv", f"v27_{FD}_runs.csv"):
        p = os.path.join(fl.RESULT_DIR, name)
        if os.path.exists(p):
            for _, r in pd.read_csv(p).iterrows():
                ref[(float(r.rmax), int(r.seed))] = float(r.rmse_cycles)
    return ref


tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)

# per-engine windows, exactly as v16 builds them
eng = []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32)
    n = len(v)
    if n >= WIN:
        eng.append((np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]),
                    np.arange(n - WIN, -1, -1, dtype=float)))
Xtr_all = np.concatenate([e[0] for e in eng])
rul_all = np.concatenate([e[1] for e in eng])
print(f"  {len(Xtr_all)} training windows, {len(Xte)} test engines\n", flush=True)

ref = reference()
done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.rmax, p.seed))
    print(f"resuming: {len(done)} rows\n", flush=True)

for rmax in RMAXES:
    ytr = (np.minimum(rul_all, rmax) / rmax).astype(np.float32)
    for seed in SEEDS:
        if (rmax, seed) in done:
            continue
        ts = time.time()
        net = fl.train_net(Xtr_all, ytr, arch="lstm", seed=seed, epochs=EPOCHS, threads=6)
        pred = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
        r = fl.rmse(pred, rul_true)
        row = dict(fd=FD, rmax=rmax, seed=seed, rmse_cycles=r,
                   score=cm.cmapss_score(pred, rul_true),
                   ref_rmse=ref.get((rmax, seed), np.nan), secs=round(time.time() - ts, 1))
        pd.DataFrame(dict(fd=FD, rmax=rmax, seed=seed, unit=units, rul_true=rul_true,
                          pred=pred)).to_csv(OUT_PRED, mode="a",
                                             header=not os.path.exists(OUT_PRED), index=False)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"  R_max={rmax:>6.1f} s{seed:<4} RMSE={r:8.4f}  the run it repeats "
              f"{row['ref_rmse']:8.4f}  difference {r - row['ref_rmse']:+.2e}  ({row['secs']}s)",
              flush=True)

d = pd.read_csv(OUT)
print(d.groupby("rmax").agg(rmse=("rmse_cycles", "mean"), ref=("ref_rmse", "mean"),
                            n=("seed", "size")).round(4).to_string())
