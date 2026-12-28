"""
V16b -- the C-MAPSS LSTM without a label horizon, with the target scaled as in every other
column of the sweep.

v16 scales the target of each horizon by that horizon, min(RUL, R_max) / R_max, and ran the
case without a horizon as R_max = 1e6. The target then lies between 0 and 3e-4 on FD001, a
range far below the step size of the optimiser, so the network's output wanders on a scale
of about 4e-3 and, multiplied back by 1e6, gives errors of about 4000 cycles on both FD001
and FD004 whatever the data: the scaling, not the absence of a horizon, set that error.

Here the case without a horizon takes R_max equal to the longest remaining life of any
training window, so that min(RUL, R_max) = RUL everywhere and the target spans [0, 1], as
the target of every capped column does. Model, features, window, seeds, epochs and scoring
are those of v16. Each engine's prediction is saved, so that the distribution of the error,
and not only its root mean square, can be reported.

usage:  python v16b_uncapped.py [FD001|FD004] [seeds] [epochs]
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
WIN = 30
OUT = os.path.join(fl.RESULT_DIR, f"v16b_{FD}_uncapped_runs.csv")
PRED = os.path.join(fl.RESULT_DIR, f"v16b_{FD}_uncapped_predictions.csv")

fl.banner(f"V16b C-MAPSS {FD} without a horizon, target scaled to [0, 1]  seeds={SEEDS}")

tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)
ns = fl.rmse(np.full_like(rul_true, rul_true.mean()), rul_true)

eng = []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32)
    n = len(v)
    if n >= WIN:
        eng.append((np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]),
                    np.arange(n - WIN, -1, -1, dtype=float)))   # RUL at window end
Xtr_all = np.concatenate([e[0] for e in eng])
rul_all = np.concatenate([e[1] for e in eng])
rmax = float(rul_all.max())          # no window is capped
ytr = (rul_all / rmax).astype(np.float32)
print(f"  {len(Xtr_all)} training windows, longest RUL {rmax:.0f} cycles, "
      f"no-skill {ns:.2f} cycles\n", flush=True)

done = set()
if os.path.exists(OUT):
    done = set(pd.read_csv(OUT).seed)
for seed in SEEDS:
    if seed in done:
        continue
    ts = time.time()
    net = fl.train_net(Xtr_all, ytr, arch="lstm", seed=seed, epochs=EPOCHS, threads=6)
    pred = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
    err = pred - rul_true
    row = dict(fd=FD, rmax=rmax, seed=seed, rmse_cycles=fl.rmse(pred, rul_true),
               mae_cycles=float(np.mean(np.abs(err))),
               median_abs_cycles=float(np.median(np.abs(err))),
               max_abs_cycles=float(np.max(np.abs(err))),
               score=cm.cmapss_score(pred, rul_true), noskill=ns,
               secs=round(time.time() - ts, 1))
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    pd.DataFrame(dict(fd=FD, seed=seed, unit=units, rul_true=rul_true, pred=pred)).to_csv(
        PRED, mode="a", header=not os.path.exists(PRED), index=False)
    print(f"  seed {seed}: RMSE {row['rmse_cycles']:.2f}  MAE {row['mae_cycles']:.2f}  "
          f"median |err| {row['median_abs_cycles']:.2f}  max |err| {row['max_abs_cycles']:.1f}"
          f"  ({row['secs']}s)", flush=True)

d = pd.read_csv(OUT)
print(f"\n  {FD} without a horizon: RMSE {d.rmse_cycles.mean():.2f} +- {d.rmse_cycles.std():.2f} "
      f"cycles over {len(d)} seed(s); MAE {d.mae_cycles.mean():.2f}")
