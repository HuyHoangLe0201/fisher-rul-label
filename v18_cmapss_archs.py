"""
V18 — architecture families on C-MAPSS (R1.3 and R2.3).

The earlier architecture study (E4) covered four families but only four of the ten
PRONOSTIA/NASA units, and those two datasets are now the negative control rather than the
primary evidence. Everything reported on C-MAPSS so far used an LSTM. This closes that gap:
the same label-horizon comparison, at the horizon that is optimal and at one that is not,
run across four architecture families on the benchmark where published baselines exist.

usage:  python v18_cmapss_archs.py [FD001|FD004] [archs] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl

FD = sys.argv[1] if len(sys.argv) > 1 else "FD001"
ARCHS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["lstm", "cnn", "attn", "tcn"]
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 13]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
# the empirical optimum and a deliberately poor horizon, so the label effect is visible
RMAXES = [float(x) for x in os.environ.get("FL_RMAX", "125,50").split(",")]
WIN = 30
OUT = os.path.join(fl.RESULT_DIR, f"v18_{FD}_runs.csv")

fl.banner(f"V18 C-MAPSS {FD} architectures  archs={ARCHS} R_max={RMAXES} "
          f"seeds={SEEDS} epochs={EPOCHS}")

tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)
Xte, elapsed, units = cm.build_test(ten, cols, WIN)
ns = fl.rmse(np.full_like(rul_true, np.clip(rul_true, 0, 125).mean()), rul_true)

eng = []
for _, g in trn.groupby("unit"):
    v = g[cols].to_numpy(np.float32)
    n = len(v)
    if n >= WIN:
        eng.append(np.stack([v[i - WIN:i] for i in range(WIN, n + 1)]))
rul_all = np.concatenate([np.arange(len(e) - 1, -1, -1, dtype=float) for e in eng])
Xtr_all = np.concatenate(eng)
print(f"  {tr.unit.nunique()} train / {te.unit.nunique()} test engines, "
      f"{len(cols)} channels, {len(Xtr_all)} windows, no-skill {ns:.2f} cycles\n",
      flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.rmax, p.arch, p.seed))
    print(f"resuming: {len(done)} rows\n", flush=True)

t0 = time.time()
for rmax in RMAXES:
    ytr = (np.minimum(rul_all, rmax) / rmax).astype(np.float32)
    for arch in ARCHS:
        for seed in SEEDS:
            if (rmax, arch, seed) in done:
                continue
            ts = time.time()
            net = fl.train_net(Xtr_all, ytr, arch=arch, seed=seed, epochs=EPOCHS,
                               threads=6)
            pred = np.clip(fl.predict(net, Xte) * rmax, 0.0, None)
            r = fl.rmse(pred, rul_true)
            row = dict(fd=FD, rmax=rmax, arch=arch, seed=seed, rmse_cycles=r,
                       score=cm.cmapss_score(pred, rul_true), noskill=ns,
                       skill=1 - r / ns, secs=round(time.time() - ts, 1))
            pd.DataFrame([row]).to_csv(OUT, mode="a",
                                       header=not os.path.exists(OUT), index=False)
            print(f"  Rmax={rmax:>5.0f} {arch:<5} s{seed:<5} RMSE={r:7.2f} cyc  "
                  f"skill={row['skill']:+.3f} ({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

d = pd.read_csv(OUT)
fl.banner(f"V18 {FD}: is the label-horizon effect architecture-independent?")
piv = d.groupby(["arch", "rmax"]).rmse_cycles.agg(["mean", "std"]).reset_index()
print(f"  {'arch':<7}" + "".join(f"{'Rmax='+str(int(r)):>16}" for r in sorted(RMAXES))
      + f"{'ratio':>9}")
for a in sorted(d.arch.unique()):
    s = d[d.arch == a].groupby("rmax").rmse_cycles.mean()
    if len(s) < len(RMAXES):
        continue
    cells = "".join(f"{s[r]:>10.2f}+-{d[(d.arch==a)&(d.rmax==r)].rmse_cycles.std():>4.2f}"
                    for r in sorted(RMAXES))
    print(f"  {a:<7}{cells}{max(s)/min(s):>9.2f}x")
print(f"\n  no-skill = {ns:.2f} cycles; published LSTM baselines on FD001 ~16-18 cycles")
fl.save_csv(piv, f"v18_{FD}_summary.csv")
