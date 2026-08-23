"""
V23 -- decisive test of the mechanism claim.

The revised reading of the C-MAPSS horizon effect says a tighter cap does not improve what
the model learns; it only compresses the target. That rests on eps = est/Rmax being nearly
constant, where est was obtained by subtracting the truncation floor in quadrature -- a step
that assumes the two error sources are independent.

This avoids the assumption. Evaluate every model on the SAME subset of test engines, those
whose true remaining life is below the smallest horizon swept, so that no cap in the sweep
ever truncates them. On that common subset the truncation floor is identically zero for all
models, and any difference is purely what the model learned.

  if a tighter cap genuinely helps  -> error on the common subset FALLS with smaller Rmax
  if it only compresses the target  -> error on the common subset is flat or rises
"""
import os
import time
import numpy as np
import pandas as pd
import cmapss as cm
import fisher_lab as fl

FD = "FD001"
RMAXES = [90.0, 125.0, 175.0, 250.0]
SEEDS = [42, 7, 13]
EPOCHS, WIN = 30, 30
CUT = 85.0           # engines with true RUL <= CUT are never truncated by any cap above
OUT = os.path.join(fl.RESULT_DIR, "v23_runs.csv")

fl.banner(f"V23 common-subset test on {FD}  (engines with true RUL <= {CUT:.0f})")
tr = cm.load_raw(FD, "train"); te = cm.load_raw(FD, "test")
rul = cm.load_rul(FD); cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)
mask = rul <= CUT
print(f"  common subset: {mask.sum()} of {len(rul)} test engines, "
      f"RUL {rul[mask].min():.0f}-{rul[mask].max():.0f}", flush=True)

eng = []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32); n = len(v)
    if n >= WIN:
        eng.append((np.stack([v[i-WIN:i] for i in range(WIN, n+1)]),
                    np.arange(n-WIN, -1, -1, dtype=float)))
Xtr = np.concatenate([e[0] for e in eng]); rul_all = np.concatenate([e[1] for e in eng])

done = set()
if os.path.exists(OUT):
    _p = pd.read_csv(OUT); done = set(zip(_p.rmax, _p.seed))
    print(f"  resuming: {len(done)} runs on disk", flush=True)
rows = []
t0 = time.time()
for rmax in RMAXES:
    y = (np.minimum(rul_all, rmax)/rmax).astype(np.float32)
    for seed in SEEDS:
        if (rmax, seed) in done:
            continue
        ts = time.time()
        net = fl.train_net(Xtr, y, arch="lstm", seed=seed, epochs=EPOCHS, threads=6)
        pred = np.clip(fl.predict(net, Xte)*rmax, 0.0, None)
        rows.append(dict(rmax=rmax, seed=seed,
                         rmse_all=fl.rmse(pred, rul),
                         rmse_common=fl.rmse(pred[mask], rul[mask]),
                         bias_common=float(np.mean(pred[mask]-rul[mask])),
                         secs=round(time.time()-ts, 1)))
        pd.DataFrame([rows[-1]]).to_csv(OUT, mode="a",
                                        header=not os.path.exists(OUT), index=False)
        print(f"  Rmax={rmax:>5.0f} s{seed:<5} all={rows[-1]['rmse_all']:6.2f}  "
              f"common={rows[-1]['rmse_common']:6.2f}  "
              f"bias={rows[-1]['bias_common']:+6.2f}  ({rows[-1]['secs']}s)", flush=True)

d = pd.read_csv(OUT)
print(f"\ntotal {time.time()-t0:.0f}s")
fl.banner("V23: error on engines no cap ever truncates")
s = d.groupby("rmax").agg(all=("rmse_all","mean"), common=("rmse_common","mean"),
                          sd=("rmse_common","std"), bias=("bias_common","mean"))
print(s.round(3).to_string())
lo, hi = s.index.min(), s.index.max()
print(f"\n  common-subset error at Rmax={lo:.0f}: {s.loc[lo,'common']:.2f}")
print(f"  common-subset error at Rmax={hi:.0f}: {s.loc[hi,'common']:.2f}")
print(f"  => a tighter cap {'HELPS' if s.loc[lo,'common'] < s.loc[hi,'common'] else 'does NOT help'}"
      f" on engines it never truncates")
