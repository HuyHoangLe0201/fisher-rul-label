"""
V16 — the clipping horizon R_max on C-MAPSS, in the field's own label space.

The piecewise-linear capped-RUL target min(RUL, R_max) is THE standard label of the
C-MAPSS literature; R_max = 125-130 has been used since 2008 and was chosen empirically,
without a principled derivation. The cap is a crude resolution-allocation device: it
assigns zero label resolution to the early, flat, uninformative part of life -- which is
exactly what Theorem 1 prescribes, implemented as a step instead of |g'| ~ sqrt(I).

Framework prediction, computed from the fitted degradation curve BEFORE running this
(results/v16_predict.log): discarding the first q of the cumulative sqrt(I) mass leaves
an informative horizon of 163 / 152 / 133 / 114 / 89 cycles for q = .01/.02/.05/.10/.20
on the median training life. So the framework brackets the field's 125-130.

This sweep measures where the empirical optimum actually is. Everything else -- model,
features, seeds, evaluation -- is held fixed, so only the label horizon varies.

usage:  python v16_rmax.py [FD001|FD004] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl

FD = sys.argv[1] if len(sys.argv) > 1 else "FD001"
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 7, 13]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
RMAXES = [float(x) for x in os.environ.get("FL_RMAXES", "50,70,90,110,125,145,175,250,1e6").split(",")]
WIN = 30
OUT = os.path.join(fl.RESULT_DIR, f"v16_{FD}_runs.csv")

fl.banner(f"V16 R_max sweep on C-MAPSS {FD}  seeds={SEEDS} epochs={EPOCHS}")

tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)
ns = fl.rmse(np.full_like(rul_true, rul_true.mean()), rul_true)
print(f"  {tr.unit.nunique()} train / {te.unit.nunique()} test engines, "
      f"{len(cols)} channels, no-skill {ns:.2f} cycles", flush=True)

# per-engine window cache (features are independent of R_max)
eng = []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32)
    n = len(v)
    if n >= WIN:
        eng.append((np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]),
                    np.arange(n - WIN, -1, -1, dtype=float)))   # RUL at window end
Xtr_all = np.concatenate([e[0] for e in eng])
rul_all = np.concatenate([e[1] for e in eng])
print(f"  {len(Xtr_all)} training windows\n", flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.rmax, p.seed))
    print(f"resuming: {len(done)} rows\n", flush=True)

t0 = time.time()
for rmax in RMAXES:
    ytr = (np.minimum(rul_all, rmax) / rmax).astype(np.float32)
    for seed in SEEDS:
        if (rmax, seed) in done:
            continue
        ts = time.time()
        net = fl.train_net(Xtr_all, ytr, arch="lstm", seed=seed, epochs=EPOCHS,
                           threads=6)
        pred = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
        r = fl.rmse(pred, rul_true)
        sc = cm.cmapss_score(pred, rul_true)
        row = dict(fd=FD, rmax=rmax, seed=seed, rmse_cycles=r, score=sc,
                   noskill=ns, skill=1 - r / ns, secs=round(time.time() - ts, 1))
        pd.DataFrame([row]).to_csv(OUT, mode="a",
                                   header=not os.path.exists(OUT), index=False)
        print(f"  Rmax={rmax:>9.0f} s{seed:<5} RMSE={r:7.2f} cyc  score={sc:9.1f}  "
              f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

d = pd.read_csv(OUT)
fl.banner(f"V16 {FD}: RMSE in cycles vs the label horizon R_max")
s = d.groupby("rmax").agg(rmse=("rmse_cycles", "mean"), sd=("rmse_cycles", "std"),
                          score=("score", "mean"), n=("rmse_cycles", "size"))
best = float(s.rmse.idxmin())
print(s.round(3).to_string())
print(f"\n  empirical optimum R_max = {best:.0f} cycles  (RMSE {s.rmse.min():.2f})")
print(f"  field convention          = 125-130 cycles")
print(f"  framework prediction      = 114-152 cycles (q = 0.02-0.10 of sqrt(I) mass)")
print(f"  uncapped (R_max -> inf)   = {s.rmse.iloc[-1]:.2f} cycles, "
      f"i.e. {fl.improvement(s.rmse.iloc[-1], s.rmse.min()):+.1f}% worse than the optimum")
fl.save_csv(s.reset_index(), f"v16_{FD}_summary.csv")
