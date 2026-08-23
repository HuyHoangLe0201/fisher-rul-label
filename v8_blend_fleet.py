"""
V8 — the deployability test: blend family with FLEET-PRIOR parameters.

V7 showed the regularised blend g_gamma = (1-gamma)(1-tau) + gamma*y*(tau) gives a
non-negative gain on 10/10 units, mean +21.3%, but it used each unit's OWN fitted
degradation parameters (oracle access to the test unit's full history).

Here the test unit contributes nothing:
  * bearings  : failure ratio calibrated on the 5 training bearings only;
                beta for the test unit = median NLS beta of the training bearings
                in the SAME operating condition (the deployable fleet prior).
  * batteries : (alpha_b, b) for the test cell = median of the other three cells.
  * training units keep their own fitted parameters, which is realistic: historical
    units have complete run-to-failure records, only the unit in service does not.

Prediction under test, stated before running: the linear component of the blend
carries no parameter dependence, so g_gamma inherits only a fraction gamma of the
parameter sensitivity. At gamma=1 the fleet prior destroyed the gain (-1.3 % on
cells, -10.1 % on bearings). If the blend is the right object, gamma<1 should
retain a positive gain under the same prior.

usage:  python v8_blend_fleet.py battery|bearing [archs] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

DOMAIN = sys.argv[1] if len(sys.argv) > 1 else "battery"
ARCHS = sys.argv[2].split(",") if len(sys.argv) > 2 else (
    ["lstm", "cnn"] if DOMAIN == "battery" else ["lstm"])
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 13]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else (80 if DOMAIN == "battery" else 40)
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]

OUT = os.path.join(fl.RESULT_DIR, f"v8_{DOMAIN}_runs.csv")
fl.banner(f"V8 blend + FLEET PRIOR — {DOMAIN}  archs={ARCHS} seeds={SEEDS} "
          f"epochs={EPOCHS}")


def nls_beta(hi, lo=0.2, hi_b=120.0, n=240):
    tau = np.linspace(0.0, 1.0, len(hi))
    grid = np.geomspace(lo, hi_b, n)
    sse = [float(np.sum((fl.y_power(tau, b) - hi) ** 2)) for b in grid]
    return float(grid[int(np.argmin(sse))])


def blend(y_star_grid, gamma):
    return (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * y_star_grid


# ---------------------------------------------------------------- load once --
if DOMAIN == "battery":
    raw = {c: pv.eol_anchored_soh(c, eol_frac=0.80) for c in fl.BATTERY_CELLS}
    own = {c: fl.fit_battery_params(raw[c]) for c in raw}
    UNITS = list(raw)
    WIN, EXTRA = fl.BATTERY_WIN, "battery"
    for c in UNITS:
        print(f"  {c}: own fit ab={own[c]['ab']:.3f} b={own[c]['b']:.3f} "
              f"R2={own[c]['r2']:.3f}", flush=True)
else:
    bear = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    UNITS = sorted(bear)
    WIN, EXTRA = fl.BEARING_WIN, "bearing"

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev.test_unit, prev.gamma, prev.arch, prev.seed))
    print(f"resuming: {len(done)} runs on disk", flush=True)

t0 = time.time()
for test_unit, train_units in pv.lobo_folds(UNITS):
    # ---- fold-local calibration, test unit excluded from everything ---------
    if DOMAIN == "battery":
        sig = raw
        params = {c: (own[c]["ab"], own[c]["b"]) for c in train_units}
        ab_p = float(np.median([own[c]["ab"] for c in train_units]))
        b_p = float(np.median([own[c]["b"] for c in train_units]))
        params[test_unit] = (ab_p, b_p)
        ys = {u: fl.y_battery(fl.TAU_FINE, ab=params[u][0], b=params[u][1])
              for u in UNITS}
        cvi_te = fl.compute_CVI(fl.y_battery, fl.TAU, ab=ab_p, b=b_p)
        n_cyc = {u: len(raw[u]) for u in UNITS}
        desc = f"ab={ab_p:.3f},b={b_p:.3f} (fleet of {len(train_units)})"
    else:
        ratio = pv.calibrate_failure_ratio([bear[u]["rms"] for u in train_units])
        sig = {u: pv.deployable_hi(bear[u]["rms"], ratio) for u in UNITS}
        betas = {u: nls_beta(sig[u]) for u in train_units}
        cond_te = bear[test_unit]["cond"]
        same = [betas[u] for u in train_units if bear[u]["cond"] == cond_te]
        b_prior = float(np.median(same)) if same else float(np.median(list(betas.values())))
        params = dict(betas)
        params[test_unit] = b_prior
        ys = {u: fl.y_power(fl.TAU_FINE, params[u]) for u in UNITS}
        cvi_te = fl.compute_CVI(fl.y_power, fl.TAU, beta=b_prior)
        n_cyc = {u: len(bear[u]["rms"]) for u in UNITS}
        desc = (f"beta={b_prior:.2f} (fleet, cond {cond_te}, "
                f"n={len(same)})  ratio={ratio:.2f}")

    print(f"\n--- test={test_unit}  {desc}  CVI={cvi_te:.3f}", flush=True)

    for gamma in GAMMAS:
        ds, grids = {}, {}
        for u in UNITS:
            g = blend(ys[u], gamma)
            fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
            ds[u] = pv.build_dataset_v2(sig[u], fns, WIN, include_tau=False,
                                        split=None, extra=EXTRA)
            grids[u] = {"blend": g}
        Xtr, ytr = pv.assemble_cross_unit(ds, train_units, "blend")
        dte = ds[test_unit]

        for arch in ARCHS:
            for seed in SEEDS:
                if (test_unit, gamma, arch, seed) in done:
                    continue
                ts = time.time()
                net = fl.train_net(Xtr, ytr, arch=arch, seed=seed,
                                   epochs=EPOCHS, threads=6)
                mm, _, _ = pv.evaluate_v2(net, dte["X"], dte["tau"], dte["y_obs"],
                                          "blend", grids[test_unit],
                                          total_cycles=n_cyc[test_unit])
                row = dict(test_unit=test_unit, domain=DOMAIN, CVI=cvi_te,
                           param=desc, gamma=gamma, arch=arch, seed=seed,
                           secs=round(time.time() - ts, 1), **mm)
                pd.DataFrame([row]).to_csv(OUT, mode="a",
                                           header=not os.path.exists(OUT),
                                           index=False)
                print(f"    g={gamma:<5} {arch:<5} s{seed:<5} "
                      f"rmse_tau={mm['rmse_tau']:.4f} "
                      f"skill={mm['skill_score']:+.3f} "
                      f"{'BEATS' if mm['beats_noskill'] else '     '} "
                      f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
d = pd.read_csv(OUT)
fl.banner(f"V8 {DOMAIN}: blend under a fleet prior (no test-unit data)")
print(f"  {'unit':<12}{'CVI':>8}  " + "".join(f"g={g:<7}" for g in GAMMAS)
      + f"{'gamma*':>8}{'best vs lin':>13}{'g=.75 vs lin':>14}")
rows = []
for u in sorted(d.test_unit.unique(), key=lambda x: d[d.test_unit == x].CVI.iloc[0]):
    s = d[d.test_unit == u]
    p = s.groupby("gamma").rmse_tau.mean()
    if len(p) < len(GAMMAS):
        continue
    rows.append(dict(unit=u, domain=DOMAIN, CVI=s.CVI.iloc[0],
                     gamma_star=float(p.idxmin()),
                     best_vs_lin=fl.improvement(p.loc[0.0], p.min()),
                     g075_vs_lin=fl.improvement(p.loc[0.0], p.loc[0.75]),
                     g1_vs_lin=fl.improvement(p.loc[0.0], p.loc[1.0])))
    print(f"  {u:<12}{s.CVI.iloc[0]:8.3f}  "
          + "".join(f"{p.loc[g]:<9.4f}" for g in GAMMAS)
          + f"{rows[-1]['gamma_star']:8.2f}{rows[-1]['best_vs_lin']:+12.1f}%"
          + f"{rows[-1]['g075_vs_lin']:+13.1f}%")
if rows:
    r = pd.DataFrame(rows)
    fl.save_csv(r, f"v8_{DOMAIN}_summary.csv")
    print(f"\n  best gamma vs linear : mean {r.best_vs_lin.mean():+.1f}%  "
          f"non-negative {(r.best_vs_lin >= 0).sum()}/{len(r)}")
    print(f"  gamma=0.75 vs linear : mean {r.g075_vs_lin.mean():+.1f}%  "
          f"positive {(r.g075_vs_lin > 0).sum()}/{len(r)}")
    print(f"  gamma=1    vs linear : mean {r.g1_vs_lin.mean():+.1f}%  "
          f"positive {(r.g1_vs_lin > 0).sum()}/{len(r)}")
