"""
V15 — label design on C-MAPSS, the benchmark where the task is actually learnable.

Setting (no defect from the PRONOSTIA/NASA runs is present here):
  * 100 (FD001) / 249 (FD004) training engines -> cross-unit transfer works
  * features are raw sensors; the target is the official held-out RUL in cycles
  * test engines truncated at an unknown point -> tau cannot leak
  * no-skill (predict the mean capped RUL) = 41.6 cycles on FD001, 55.2 on FD004,
    so a working model beats it by a wide margin and there is signal to modulate

Pre-registered prediction. The manuscript's Table 2 assigns turbofan an EXPONENTIAL
family with alpha 0.3-0.8 and CVI 0.17-0.44 -> Regime 1, "minimal" benefit. Fitting the
empirical mean degradation curve rejects that family (exponential R2 = -0.19, i.e. worse
than a constant) in favour of a POWER LAW with beta = 2.73 (R2 = +0.89), giving
CVI = 1.23 -> Regime 3, "label redesign strongly indicated". The corrected diagnostic
therefore predicts a substantial benefit here, and the uncorrected one predicts none.
This experiment discriminates between them.

Arms:
  gamma in {0, .25, .5, .75, 1}  blend  g = (1-gamma)(1-tau) + gamma (1 - tau^beta)
  'pwlin'  the field-standard piecewise-linear capped-RUL target (R_max = 125),
           trained and evaluated directly in cycle units

usage:  python v15_cmapss.py [FD001|FD004] [seeds] [epochs]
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
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
WIN = 30
RCAP = 125.0
OUT = os.path.join(fl.RESULT_DIR, f"v15_{FD}_runs.csv")

fl.banner(f"V15 C-MAPSS {FD}  seeds={SEEDS} epochs={EPOCHS} win={WIN}")

tr = cm.load_raw(FD, "train")
te = cm.load_raw(FD, "test")
rul_true = cm.load_rul(FD)
cols = cm.informative_sensors(tr)
trn, ten = cm.normalise(tr, [te], cols)

grid, curve, _ = cm.health_indicator(trn, cols)
bgrid = np.geomspace(0.3, 12.0, 500)
beta = float(bgrid[int(np.argmin([np.sum((fl.y_power(grid, b) - curve) ** 2)
                                  for b in bgrid]))])
r2 = 1 - np.sum((curve - fl.y_power(grid, beta)) ** 2) / (
    np.sum((curve - curve.mean()) ** 2) + 1e-12)
cvi = fl.compute_CVI(fl.y_power, fl.TAU, beta=beta)
print(f"  fitted power law beta={beta:.3f}  R2={r2:+.4f}  CVI={cvi:.3f}")
print(f"  manuscript Table 2 for turbofan: exponential, CVI 0.17-0.44 (Regime 1)")
print(f"  n_train_engines={tr.unit.nunique()}  n_test={te.unit.nunique()}  "
      f"n_channels={len(cols)}", flush=True)

Xte, elapsed, units = cm.build_test(ten, cols, WIN)
ns_pred = np.full_like(rul_true, np.clip(rul_true, 0, RCAP).mean())
ns_rmse = fl.rmse(ns_pred, rul_true)
print(f"  no-skill RMSE = {ns_rmse:.2f} cycles\n", flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.arm, p.seed))
    print(f"resuming: {len(done)} rows\n", flush=True)

t0 = time.time()
arms = [("blend", g) for g in GAMMAS] + [("pwlin", None)]
for arm_kind, gamma in arms:
    arm = f"g{gamma}" if arm_kind == "blend" else "pwlin"
    if arm_kind == "blend":
        fn, g_grid = cm.blend_label(beta, gamma, kind="power")
        Xtr, ytr, tau_tr = cm.build_train(trn, cols, fn, WIN)
    else:
        # field standard: target = min(RUL, 125)/125, predicted directly in cycle space
        def fn_pw(tau, _=None):
            return np.zeros_like(tau)          # placeholder, replaced below
        Xs, ys = [], []
        for _, gdf in trn.groupby("unit"):
            v = gdf[cols].to_numpy(np.float32)
            n = len(v)
            if n < WIN:
                continue
            for i in range(WIN, n + 1):
                Xs.append(v[i - WIN:i])
                ys.append(min(n - i, RCAP) / RCAP)
        Xtr, ytr = np.stack(Xs), np.asarray(ys, np.float32)
        g_grid = None

    for seed in SEEDS:
        if (arm, seed) in done:
            continue
        ts = time.time()
        net = fl.train_net(Xtr, ytr, arch="lstm", seed=seed, epochs=EPOCHS,
                           threads=6)
        pred = fl.predict(net, Xte)
        if arm_kind == "blend":
            tau_hat = fl.invert_label(pred, g_grid, fl.TAU_FINE)
            rul_hat = cm.rul_from_tau(tau_hat, elapsed, RCAP)
        else:
            rul_hat = np.clip(pred * RCAP, 0.0, RCAP)
        r = fl.rmse(rul_hat, rul_true)
        sc = cm.cmapss_score(rul_hat, rul_true)
        row = dict(fd=FD, arm=arm, gamma=gamma if gamma is not None else -1,
                   beta=beta, CVI=cvi, seed=seed, rmse_cycles=r, score=sc,
                   noskill_rmse=ns_rmse, skill=1 - r / ns_rmse,
                   n_train=len(Xtr), secs=round(time.time() - ts, 1))
        pd.DataFrame([row]).to_csv(OUT, mode="a",
                                   header=not os.path.exists(OUT), index=False)
        print(f"  {arm:<7} s{seed:<5} RMSE={r:7.2f} cyc  score={sc:10.1f}  "
              f"skill={row['skill']:+.3f} ({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

d = pd.read_csv(OUT)
fl.banner(f"V15 {FD}: RMSE in cycles vs the official held-out RUL")
s = d.groupby("arm").agg(rmse=("rmse_cycles", "mean"), sd=("rmse_cycles", "std"),
                         score=("score", "mean"), skill=("skill", "mean"),
                         n=("rmse_cycles", "size")).sort_values("rmse")
print(s.round(3).to_string())
if "g0.0" in s.index:
    base = s.loc["g0.0", "rmse"]
    print(f"\n  improvement over the linear label (gamma=0):")
    for a in s.index:
        print(f"    {a:<7} {fl.improvement(base, s.loc[a,'rmse']):+7.1f}%")
print(f"\n  no-skill = {ns_rmse:.2f} cycles; published LSTM baselines on FD001 "
      f"are ~16-18 cycles")
