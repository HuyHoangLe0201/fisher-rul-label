"""
V22 -- the Fisher frame used properly, on real data.

Every label in the submitted manuscript, and every label in this revision so far, was
built assuming constant observation noise. Under that assumption Corollary 1 gives
g* = y* exactly, so the Fisher construction can add nothing: it reduces to the physics
curve. That is why no experiment in this study has yet shown the framework doing anything
its own degradation model could not.

But the data are not homoscedastic. The residual of the state of health about a local
smooth fit varies by a factor of 5.5 to 10.1 over the lifetime of the four NASA cells.
Building g* with the measured sigma(tau) moves it away from y* by ||g*-y*||_2 = 0.047,
0.058, 0.034 and 0.142 -- the range in which the controlled simulation of Section 7.2
measured gains of 12 to 17 % of the physics label.

This experiment tests that on the real cells. Arms:
    linear          1 - tau
    physics         y*(tau), which equals the constant-noise Fisher label
    fisher_hetero   g* built from the measured sigma(tau)
Leave-one-cell-out, EoL-anchored records, no tau in the features, label-invariant score.
"""
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import fisher_lab as fl
import protocol_v2 as pv

ARCHS = ["lstm", "cnn"]
SEEDS = [42, 7, 13]
EPOCHS = 80
WIN = fl.BATTERY_WIN
T = fl.TAU_FINE
OUT = os.path.join(fl.RESULT_DIR, "v22_runs.csv")

fl.banner("V22 heteroscedastic Fisher label on the NASA cells")


def sigma_profile(soh):
    """Empirical observation noise: residual about a local smooth fit, per tau."""
    n = len(soh)
    t = np.linspace(0.0, 1.0, n)
    w = max(7, (n // 12) * 2 + 1)
    sm = savgol_filter(soh, min(w, n // 2 * 2 - 1), 2)
    res = soh - sm
    sd = np.array([np.std(res[(t >= x - 0.12) & (t < x + 0.12)]) for x in T])
    return np.maximum(savgol_filter(sd, 501, 2), 1e-4)


cells = {}
for c in fl.BATTERY_CELLS:
    soh = pv.eol_anchored_soh(c, eol_frac=0.80)
    fit = fl.fit_battery_params(soh)
    sd = sigma_profile(soh)
    ys = fl.y_battery(T, ab=fit["ab"], b=fit["b"])
    gh = fl.fisher_label(fl.y_battery, T, sigma2=lambda tt, _s=sd: np.interp(tt, T, _s) ** 2,
                         ab=fit["ab"], b=fit["b"])
    cells[c] = dict(soh=soh, fit=fit, sd=sd, ys=ys, gh=gh, n=len(soh))
    print(f"  {c}: ab={fit['ab']:.3f} b={fit['b']:.3f}  sigma {sd.min():.4f}-{sd.max():.4f} "
          f"({sd.max()/sd.min():.1f}x)  ||g*-y*||={fl.rmse(gh, ys):.4f}", flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.test_cell, p.label, p.arch, p.seed))
    print(f"resuming: {len(done)} rows", flush=True)

t0 = time.time()
for test_cell, train_cells in pv.lobo_folds(list(cells)):
    grids = {}
    unit_ds = {}
    for c in cells:
        m = cells[c]
        gd = {"linear": 1.0 - T, "physics": m["ys"], "fisher_hetero": m["gh"]}
        fns = {k: (lambda t, _g=v: np.interp(t, T, _g)) for k, v in gd.items()}
        unit_ds[c] = pv.build_dataset_v2(m["soh"], fns, WIN, include_tau=False,
                                         split=None, extra="battery")
        grids[c] = gd
    dte = unit_ds[test_cell]
    ns = pv.no_skill(dte["tau"])
    print(f"\n--- test={test_cell}  n={dte['n']}  noskill={ns['constant_mid']:.4f}", flush=True)

    for arch in ARCHS:
        for label in ("linear", "physics", "fisher_hetero"):
            Xtr, ytr = pv.assemble_cross_unit(unit_ds, train_cells, label)
            for seed in SEEDS:
                if (test_cell, label, arch, seed) in done:
                    continue
                ts = time.time()
                net = fl.train_net(Xtr, ytr, arch=arch, seed=seed, epochs=EPOCHS,
                                   threads=6)
                m, _, _ = pv.evaluate_v2(net, dte["X"], dte["tau"], dte["y_obs"],
                                         label, grids[test_cell],
                                         total_cycles=cells[test_cell]["n"])
                row = dict(test_cell=test_cell, label=label, arch=arch, seed=seed,
                           secs=round(time.time() - ts, 1), **m)
                pd.DataFrame([row]).to_csv(OUT, mode="a",
                                           header=not os.path.exists(OUT), index=False)
                print(f"    {arch:<5} {label:<14} s{seed:<5} rmse_tau={m['rmse_tau']:.4f} "
                      f"skill={m['skill_score']:+.3f} ({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

d = pd.read_csv(OUT)
fl.banner("V22: does modelling the noise beat the physics curve on real cells?")
print(f"  {'cell':<8}{'||g*-y*||':>11}{'linear':>10}{'physics':>10}{'fisher_het':>12}"
      f"{'het vs phy':>12}{'het vs lin':>12}")
hp, hl = [], []
for c in sorted(d.test_cell.unique()):
    s = d[d.test_cell == c].groupby("label").rmse_tau.mean()
    if not {"linear", "physics", "fisher_hetero"} <= set(s.index):
        continue
    a = fl.improvement(s["physics"], s["fisher_hetero"])
    b = fl.improvement(s["linear"], s["fisher_hetero"])
    hp.append(a); hl.append(b)
    print(f"  {c:<8}{fl.rmse(cells[c]['gh'], cells[c]['ys']):>11.4f}{s['linear']:>10.4f}"
          f"{s['physics']:>10.4f}{s['fisher_hetero']:>12.4f}{a:>+11.1f}%{b:>+11.1f}%")
if hp:
    from scipy.stats import wilcoxon
    print(f"\n  fisher_hetero vs physics: mean {np.mean(hp):+.1f}%  "
          f"positive {sum(1 for x in hp if x > 0)}/{len(hp)}")
    print(f"  fisher_hetero vs linear : mean {np.mean(hl):+.1f}%  "
          f"positive {sum(1 for x in hl if x > 0)}/{len(hl)}")
    print("\n  Section 7.2 reference (synthetic): +12.4 / +16.9 / +17.1 % over physics")
