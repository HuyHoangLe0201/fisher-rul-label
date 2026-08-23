"""
V14 — the missing cell: WITHIN-UNIT label design, done leak-free.

Every rebuild experiment so far (V2, V3, V7-V13) trained on some units and tested on a
held-out unit. But Theorem 1 is a statement about ONE degrading unit with known physics
and known observation noise. It says nothing about generalising across units. So the
cross-unit results, however robust, are out of scope for the paper's actual claim.

This runs the paper's own setting -- a single unit, temporal 70/30 split -- with the two
leaks removed:
    D1 fixed: include_tau=False       (v12 fed normalised time in as a feature)
    D2 fixed: pv.deployable_hi        (v12 normalised the HI by its own failure value)
and evaluates in the label-invariant tau metric with a no-skill reference.

Caveat that must be reported with the result: a within-unit temporal split is an
EXTRAPOLATION task (train tau<0.7, test tau>0.7), and the no-skill constant is strong
there (width/sqrt(12) = 0.087). That is inherent to the paper's protocol, not to the
label; it is why the no-skill column is printed for every cell.

usage:  FL_BETA_CLAMP=2.0,5.0 python v14_withinunit.py [gammas] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

_G = sys.argv[1] if len(sys.argv) > 1 else "0.0,0.25,0.5,0.75,1.0"
GAMMAS = [float(x) for x in _G.split(",")]
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 7, 13]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
_C = os.environ.get("FL_BETA_CLAMP")
CLAMP = tuple(float(x) for x in _C.split(",")) if _C else (2.0, 5.0)
WIN = fl.BEARING_WIN
OUT = os.path.join(fl.RESULT_DIR, "v14_runs.csv")

fl.banner(f"V14 within-unit, leak-free  gammas={GAMMAS} seeds={SEEDS} "
          f"epochs={EPOCHS} beta clamp={CLAMP}")


def nls_beta(hi):
    tau = np.linspace(0.0, 1.0, len(hi))
    grid = np.geomspace(CLAMP[0], CLAMP[1], 240)
    return float(grid[int(np.argmin([float(np.sum((fl.y_power(tau, b) - hi) ** 2))
                                     for b in grid]))])


def blend(ys, gamma):
    return (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * ys


bear = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
names = sorted(bear)

# Failure ratio from the OTHER five bearings (leave-one-out), so the HI of the unit
# under test never uses that unit's own failure level.
done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.unit, p.gamma, p.seed))
    print(f"resuming: {len(done)} rows", flush=True)

t0 = time.time()
for u in names:
    ratio = pv.calibrate_failure_ratio([bear[v]["rms"] for v in names if v != u])
    hi = pv.deployable_hi(bear[u]["rms"], ratio)
    # beta fitted on the TRAINING PORTION ONLY (first 70%), never the test window
    beta = nls_beta(hi[:int(0.7 * len(hi))])
    ys = fl.y_power(fl.TAU_FINE, beta)
    cvi = fl.compute_CVI(fl.y_power, fl.TAU, beta=beta)
    print(f"\n--- {u}  n={len(hi)}  beta(train 70% only)={beta:.2f}  CVI={cvi:.2f}  "
          f"ratio(LOO)={ratio:.2f}", flush=True)

    for gamma in GAMMAS:
        g = blend(ys, gamma)
        fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
        ds = pv.build_dataset_v2(hi, fns, WIN, include_tau=False, split=0.7,
                                 extra="bearing")
        grids = {"blend": g}
        ns = pv.no_skill(ds["tau_te"], ds["tau_tr"])
        for seed in SEEDS:
            if (u, gamma, seed) in done:
                continue
            ts = time.time()
            net = fl.train_net(ds["Xtr"], ds["blend_tr"], arch="lstm", seed=seed,
                               epochs=EPOCHS, threads=6)
            m, _, _ = pv.evaluate_v2(net, ds["Xte"], ds["tau_te"], ds["y_obs_te"],
                                     "blend", grids,
                                     total_cycles=len(bear[u]["rms"]),
                                     tau_tr=ds["tau_tr"])
            row = dict(unit=u, beta=beta, CVI=cvi, gamma=gamma, seed=seed,
                       n_tr=len(ds["Xtr"]), n_te=len(ds["Xte"]),
                       secs=round(time.time() - ts, 1), **m)
            pd.DataFrame([row]).to_csv(OUT, mode="a",
                                       header=not os.path.exists(OUT), index=False)
            print(f"    g={gamma:<5} s{seed:<5} rmse_tau={m['rmse_tau']:.4f} "
                  f"(no-skill {ns['constant_mid']:.4f}) skill={m['skill_score']:+.3f} "
                  f"{'BEATS' if m['beats_noskill'] else '     '} ({row['secs']}s)",
                  flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
d = pd.read_csv(OUT)
fl.banner("V14: within-unit, leak-free -- the paper's own setting")
print(f"  {'unit':<12}{'beta':>6}{'CVI':>7}  " + "".join(f"g={g:<7}" for g in GAMMAS)
      + f"{'g*':>6}{'best v lin':>12}{'noskill':>9}")
rows = []
for u in sorted(d.unit.unique()):
    s = d[d.unit == u]
    p = s.groupby("gamma").rmse_tau.mean()
    if len(p) < len(GAMMAS):
        continue
    gs = float(p.idxmin())
    rows.append(dict(unit=u, beta=s.beta.iloc[0], CVI=s.CVI.iloc[0], gamma_star=gs,
                     best=fl.improvement(p.loc[0.0], p.min()),
                     g1=fl.improvement(p.loc[0.0], p.loc[max(GAMMAS)])))
    print(f"  {u:<12}{s.beta.iloc[0]:6.2f}{s.CVI.iloc[0]:7.2f}  "
          + "".join(f"{p.loc[g]:<9.4f}" for g in GAMMAS)
          + f"{gs:6.2f}{rows[-1]['best']:+11.1f}%"
          + f"{s.noskill_constant_mid.iloc[0]:9.4f}")
if rows:
    r = pd.DataFrame(rows)
    fl.save_csv(r, "v14_summary.csv")
    from scipy.stats import wilcoxon
    print(f"\n  best gamma vs linear : mean {r.best.mean():+.1f}%  "
          f"non-negative {(r.best >= 0).sum()}/{len(r)}")
    print(f"  gamma={max(GAMMAS)} vs linear : mean {r.g1.mean():+.1f}%  "
          f"positive {(r.g1 > 0).sum()}/{len(r)}  p={wilcoxon(r.g1).pvalue:.3f}")
    print(f"  gamma* values: {sorted(r.gamma_star.tolist())}")
    print("  frac beating no-skill by gamma:",
          d.groupby("gamma").beats_noskill.mean().round(2).to_dict())
