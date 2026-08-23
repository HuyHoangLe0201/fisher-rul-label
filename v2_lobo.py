"""
V2 — leave-one-bearing-out on the corrected protocol.

Fixes all three defects at once:
  D1  include_tau=False  and the held-out unit is a WHOLE bearing (tau 0..1),
      not a temporal tail, so no-skill is ~1/sqrt(12)=0.289 instead of 0.087.
  D2  deployable_hi with the failure ratio calibrated on the 5 TRAINING bearings.
  D3  n/a (bearings).
beta comes from the leave-one-out fleet prior, never from the test bearing.

Writes results/v2_runs.csv incrementally so partial runs are usable.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

ARCHS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lstm"]
LABELS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["linear", "fisher"]
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [42, 7, 13]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 40
# 'fleet'   : leave-one-out per-condition prior (deployable, no test-unit data)
# 'percell' : non-linear least squares on each unit's own record (oracle),
#             the symmetric counterpart of V4's percell arm
BETA_SRC = sys.argv[5] if len(sys.argv) > 5 else "fleet"


def nls_beta(hi, lo=0.2, hi_b=120.0):
    """Least-squares fit of hi ~ 1 - tau^beta on a unit's own record.

    The log-log OLS in fl.estimate_beta is unstable here (it returned 0.004 to
    25.5 across the six bearings); a direct NLS on the curve is well behaved.
    """
    y = np.asarray(hi, float)
    tau = np.linspace(0.0, 1.0, len(y))

    def sse(b):
        return float(np.sum((fl.y_power(tau, b) - y) ** 2))

    grid = np.geomspace(lo, hi_b, 240)
    b0 = float(grid[int(np.argmin([sse(b) for b in grid]))])
    try:
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(sse, bracket=None,
                            bounds=(max(lo, b0 / 3), min(hi_b, b0 * 3)),
                            method="bounded")
        if r.success and np.isfinite(r.x):
            b0 = float(r.x)
    except Exception:
        pass
    return b0

OUT = os.path.join(fl.RESULT_DIR, "v2_runs.csv")
WIN = fl.BEARING_WIN

fl.banner(f"V2 LOBO  archs={ARCHS} labels={LABELS} seeds={SEEDS} epochs={EPOCHS}")

bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
names = sorted(bearings)
print(f"units: {names}\n", flush=True)

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    if "beta_src" not in prev.columns:      # runs written before this option
        prev["beta_src"] = "fleet"
    done = set(zip(prev.test_unit, prev.beta_src, prev.arch, prev.label, prev.seed))
    print(f"resuming: {len(done)} runs already on disk\n", flush=True)

rows = []
t0 = time.time()

for test_unit, train_units in pv.lobo_folds(names):
    # --- everything below is calibrated on train_units only -----------------
    ratio = pv.calibrate_failure_ratio([bearings[u]["rms"] for u in train_units])
    beta_prior = fl.condition_median_beta(bearings, exclude=test_unit)
    global_beta = float(np.median(list(beta_prior.values()))) if beta_prior else 2.0

    if BETA_SRC == "percell":
        def beta_of(u):
            return nls_beta(pv.deployable_hi(bearings[u]["rms"], ratio))
    else:
        def beta_of(u):
            return beta_prior.get(bearings[u]["cond"], global_beta)

    # per-unit datasets, all using this fold's HI scale
    unit_ds, unit_grids = {}, {}
    for u in names:
        hi = pv.deployable_hi(bearings[u]["rms"], ratio)
        fns, grids = fl.standard_label_fns("power", beta=beta_of(u))
        unit_ds[u] = pv.build_dataset_v2(hi, fns, WIN, include_tau=False,
                                         split=None, extra="bearing")
        unit_grids[u] = grids

    dte = unit_ds[test_unit]
    ns = pv.no_skill(dte["tau"])
    n_cyc = len(bearings[test_unit]["rms"])
    print(f"--- test={test_unit} (cond {bearings[test_unit]['cond']}, "
          f"beta_prior={beta_of(test_unit):.2f}, ratio={ratio:.2f}) "
          f"n_test={dte['n']} n_cyc={n_cyc} noskill={ns['constant_mid']:.4f}",
          flush=True)

    for arch in ARCHS:
        for label in LABELS:
            Xtr, ytr = pv.assemble_cross_unit(unit_ds, train_units, label)
            for seed in SEEDS:
                key = (test_unit, BETA_SRC, arch, label, seed)
                if key in done:
                    continue
                ts = time.time()
                net = fl.train_net(Xtr, ytr, arch=arch, seed=seed,
                                   epochs=EPOCHS, threads=6)
                m, _, _ = pv.evaluate_v2(net, dte["X"], dte["tau"], dte["y_obs"],
                                         label, unit_grids[test_unit],
                                         total_cycles=n_cyc)
                row = dict(test_unit=test_unit, cond=bearings[test_unit]["cond"],
                           beta_src=BETA_SRC,
                           beta=beta_of(test_unit), ratio=ratio, arch=arch,
                           label=label, seed=seed, n_train=len(Xtr),
                           n_test=dte["n"], n_cycles=n_cyc,
                           secs=round(time.time() - ts, 1), **m)
                rows.append(row)
                pd.DataFrame([row]).to_csv(
                    OUT, mode="a", header=not os.path.exists(OUT), index=False)
                print(f"    {arch:<5} {label:<9} s{seed:<5} "
                      f"rmse_label={m['rmse_label']:.4f} "
                      f"rmse_tau={m['rmse_tau']:.4f} "
                      f"rul_cyc={m['rmse_rul_cycles']:7.1f} "
                       f"skill={m['skill_score']:+.3f} "
                      f"{'BEATS' if m['beats_noskill'] else '     '} "
                      f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s, {len(rows)} new runs -> {OUT}", flush=True)

# ---------------------------------------------------------------- summary ---
if os.path.exists(OUT):
    d = pd.read_csv(OUT)
    fl.banner("V2 summary (mean over seeds)")
    if "beta_src" not in d.columns:
        d["beta_src"] = "fleet"
    for bsrc, arch in sorted({(x, y) for x, y in zip(d.beta_src, d.arch)}):
        a = d[(d.beta_src == bsrc) & (d.arch == arch)]
        arch = f"{arch}  beta={bsrc}"
        piv = a.groupby(["test_unit", "label"])[
            ["rmse_label", "rmse_tau", "rmse_rul_cycles", "skill_score"]].mean()
        print(f"\n[{arch}]")
        hdr = (f"  {'unit':<12}{'lin_lab':>9}{'fis_lab':>9}{'imp_lab':>9}"
               f"{'lin_tau':>9}{'fis_tau':>9}{'imp_tau':>9}{'noskill':>9}")
        print(hdr)
        il, it = [], []
        for u in sorted(a.test_unit.unique()):
            try:
                L = piv.loc[(u, "linear")]
                F = piv.loc[(u, "fisher")]
            except KeyError:
                continue
            nsv = a[a.test_unit == u]["noskill_constant_mid"].iloc[0]
            a_ = fl.improvement(L.rmse_label, F.rmse_label)
            b_ = fl.improvement(L.rmse_tau, F.rmse_tau)
            il.append(a_)
            it.append(b_)
            print(f"  {u:<12}{L.rmse_label:9.4f}{F.rmse_label:9.4f}{a_:+9.1f}"
                  f"{L.rmse_tau:9.4f}{F.rmse_tau:9.4f}{b_:+9.1f}{nsv:9.4f}")
        if il:
            print(f"  {'MEAN':<12}{'':>9}{'':>9}{np.mean(il):+9.1f}"
                  f"{'':>9}{'':>9}{np.mean(it):+9.1f}")
            print(f"  fisher wins: label {sum(1 for v in il if v>0)}/{len(il)}"
                  f"   tau {sum(1 for v in it if v>0)}/{len(it)}")
        nb = a.groupby("label")["beats_noskill"].mean()
        print("  frac beating no-skill:",
              ", ".join(f"{k}={v*100:.0f}%" for k, v in nb.items()))
