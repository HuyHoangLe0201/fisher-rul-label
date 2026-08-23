"""
V7 — the blend family  g_gamma = (1-gamma)(1-tau) + gamma * y*(tau).

Motivation. The label-invariant risk is
    R[g] = int sigma_eps^2(tau; g) / g'(tau)^2 dtau
so it contains a Jacobian 1/g'^2 that J[g] = int I/|g'| does not.
Two competing effects:
    learnability   sigma_eps is smallest at g = y*  (target is affine in the signal)
    invertibility  1/g'^2 is smallest at |g'| const (the linear label)
gamma = 1 recovers Theorem 1's label (under constant noise g* = y*), gamma = 0 the
linear label. gamma is exactly the anchored-PINN fixed point parameter,
lambda/(1+lambda).

Prediction under test, stated before running: the risk-minimising gamma* DECREASES
with CV_I, crossing from gamma*=1 at low CV_I to gamma*=0 at high CV_I, with the
sign reversal already measured at CV_I ~ 1.

usage:  python v7_blend.py battery|bearing [archs] [seeds] [epochs]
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

OUT = os.path.join(fl.RESULT_DIR, f"v7_{DOMAIN}_runs.csv")
fl.banner(f"V7 blend sweep — {DOMAIN}  archs={ARCHS} seeds={SEEDS} "
          f"epochs={EPOCHS} gammas={GAMMAS}")


def blend_grid(y_star_grid, tau_grid, gamma):
    return (1.0 - gamma) * (1.0 - tau_grid) + gamma * y_star_grid


def make_units():
    """{name: dict(signal, y_star_on_TAU_FINE, cvi, n_cycles, extra, win)}"""
    units = {}
    if DOMAIN == "battery":
        for c in fl.BATTERY_CELLS:
            soh = pv.eol_anchored_soh(c, eol_frac=0.80)
            fit = fl.fit_battery_params(soh)
            ys = fl.y_battery(fl.TAU_FINE, ab=fit["ab"], b=fit["b"])
            units[c] = dict(sig=soh,
                            ys=ys,
                            cvi=fl.compute_CVI(fl.y_battery, fl.TAU,
                                               ab=fit["ab"], b=fit["b"]),
                            n_cycles=len(soh), extra="battery",
                            win=fl.BATTERY_WIN,
                            param=f"ab={fit['ab']:.3f},b={fit['b']:.3f}")
    else:
        bear = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
        names = sorted(bear)
        ratio_all = pv.calibrate_failure_ratio([bear[u]["rms"] for u in names])

        def nls_beta(hi):
            tau = np.linspace(0, 1, len(hi))
            grid = np.geomspace(0.2, 120.0, 240)
            sse = [float(np.sum((fl.y_power(tau, b) - hi) ** 2)) for b in grid]
            return float(grid[int(np.argmin(sse))])

        for u in names:
            hi = pv.deployable_hi(bear[u]["rms"], ratio_all)
            b = nls_beta(hi)
            units[u] = dict(sig=hi, ys=fl.y_power(fl.TAU_FINE, b),
                            cvi=fl.compute_CVI(fl.y_power, fl.TAU, beta=b),
                            n_cycles=len(bear[u]["rms"]), extra="bearing",
                            win=fl.BEARING_WIN, param=f"beta={b:.2f}")
    return units


units = make_units()
for u, m in units.items():
    print(f"  {u:<12} {m['param']:<26} CVI={m['cvi']:6.3f}  n={m['n_cycles']}",
          flush=True)

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev.test_unit, prev.gamma, prev.arch, prev.seed))
    print(f"\nresuming: {len(done)} runs on disk", flush=True)

t0 = time.time()
for test_unit, train_units in pv.lobo_folds(list(units)):
    m_te = units[test_unit]
    ns = pv.no_skill(np.linspace(0, 1, m_te["n_cycles"])[m_te["win"]:])
    print(f"\n--- test={test_unit} CVI={m_te['cvi']:.3f} "
          f"noskill={ns['constant_mid']:.4f}", flush=True)

    for gamma in GAMMAS:
        # per-unit blend label; each unit blends toward ITS OWN physics curve
        ds, grids = {}, {}
        for u, m in units.items():
            g = blend_grid(m["ys"], fl.TAU_FINE, gamma)
            fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
            ds[u] = pv.build_dataset_v2(m["sig"], fns, m["win"],
                                        include_tau=False, split=None,
                                        extra=m["extra"])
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
                mm, _, _ = pv.evaluate_v2(net, dte["X"], dte["tau"],
                                          dte["y_obs"], "blend", grids[test_unit],
                                          total_cycles=m_te["n_cycles"])
                row = dict(test_unit=test_unit, domain=DOMAIN, CVI=m_te["cvi"],
                           param=m_te["param"], gamma=gamma, arch=arch, seed=seed,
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
fl.banner(f"V7 {DOMAIN}: optimal blend gamma* vs CVI")
print(f"  {'unit':<12}{'CVI':>8}  " + "".join(f"g={g:<7}" for g in GAMMAS)
      + f"{'gamma*':>8}{'gain vs g=0':>13}")
res = []
for u in sorted(d.test_unit.unique(), key=lambda x: d[d.test_unit == x].CVI.iloc[0]):
    s = d[d.test_unit == u]
    prof = s.groupby("gamma").rmse_tau.mean()
    if len(prof) < len(GAMMAS):
        continue
    gstar = float(prof.idxmin())
    gain = fl.improvement(prof.loc[0.0], prof.min())
    res.append(dict(unit=u, CVI=s.CVI.iloc[0], gamma_star=gstar, gain_vs_linear=gain,
                    **{f"rmse_g{g}": prof.loc[g] for g in GAMMAS}))
    print(f"  {u:<12}{s.CVI.iloc[0]:8.3f}  "
          + "".join(f"{prof.loc[g]:<9.4f}" for g in GAMMAS)
          + f"{gstar:8.2f}{gain:+12.1f}%")
if res:
    r = pd.DataFrame(res)
    fl.save_csv(r, f"v7_{DOMAIN}_gamma_star.csv")
    from scipy.stats import spearmanr
    rho, p = spearmanr(r.CVI, r.gamma_star)
    print(f"\n  Spearman rho(CVI, gamma*) = {rho:+.3f}  p = {p:.4f}")
    print("  prediction: rho < 0  (optimal blend moves toward the linear label "
          "as CVI grows)")
