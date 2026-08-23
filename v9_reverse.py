"""
V9 — the same challenge protocol run in REVERSE, to test whether the label effect
only becomes measurable once cross-unit transfer works at all.

Diagnostic that motivated this (results/v9_diagnostic in the log):
a trivial isotonic hi->tau map transfers with mean skill
    +0.012 at 5 training units   (this is the V2 / V3 configuration)
    +0.068 at 10
    +0.098 at 16
So every earlier label comparison was run at ~zero transfer skill: the model was not
learning, and a label cannot matter in a regime where nothing generalises.

V3   trains on  6 Learning_set bearings -> tests on 11 Full_Test_Set bearings
V9   trains on 11 Full_Test_Set bearings -> tests on  6 Learning_set bearings

Same code path, same labels, same metric. If the fisher/blend effect appears in V9 and
not in V3, the moderator is the number of training units, not the label.

usage:  FL_BETA_CLAMP=2.0,5.0 python v9_reverse.py [archs] [seeds] [epochs]
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

ARCHS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lstm"]
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 7, 13]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
_G = os.environ.get("FL_GAMMAS")
GAMMAS = [float(x) for x in _G.split(",")] if _G else [0.0, 0.25, 0.5, 0.75, 1.0]
THREADS = int(os.environ.get("FL_THREADS", "6"))
_C = os.environ.get("FL_BETA_CLAMP")
CLAMP = tuple(float(x) for x in _C.split(",")) if _C else (2.0, 5.0)

# MECHANISM TEST (V11). V10 showed the physics label degrades cross-unit accuracy on
# 27/30 unit-evaluations and 5/5 training configurations. Candidate cause: 1 - tau^beta
# is a DIFFERENT function per unit, so pooling units makes the (signal -> target)
# relation inconsistent, whereas 1 - tau is common to all units. Setting
# FL_COMMON_BETA=1 gives every unit the SAME (median) beta, which restores a consistent
# pooled target while keeping the physics shape. If the degradation disappears, the
# moderator is label inconsistency across the fleet, not the physics shape itself.
COMMON_BETA = os.environ.get("FL_COMMON_BETA") == "1"
_base = "v11_commonbeta_runs" if COMMON_BETA else "v9_runs"
if fl.HEAD != "sigmoid":                      # keep head variants in separate files
    _base += f"_{fl.HEAD}"
OUT = os.path.join(fl.RESULT_DIR, _base + ".csv")
WIN = fl.BEARING_WIN
fl.banner(f"V9 reverse challenge  train=Full_Test_Set(11) test=Learning_set(6)  "
          f"beta clamp={CLAMP}  archs={ARCHS} seeds={SEEDS} epochs={EPOCHS}")


def nls_beta(hi):
    tau = np.linspace(0.0, 1.0, len(hi))
    grid = np.geomspace(CLAMP[0], CLAMP[1], 240)
    return float(grid[int(np.argmin([float(np.sum((fl.y_power(tau, b) - hi) ** 2))
                                     for b in grid]))])


def blend(ys, gamma):
    return (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * ys


tr_b = fl.load_bearing_set(fl.PRONOSTIA_FULL)     # 11 units, training
te_b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)    # 6 units, testing
tr_names, te_names = sorted(tr_b), sorted(te_b)

ratio = pv.calibrate_failure_ratio([tr_b[u]["rms"] for u in tr_names])
tr_hi = {u: pv.deployable_hi(tr_b[u]["rms"], ratio) for u in tr_names}
te_hi = {u: pv.deployable_hi(te_b[u]["rms"], ratio) for u in te_names}
tr_beta = {u: nls_beta(tr_hi[u]) for u in tr_names}

cb = defaultdict(list)
for u in tr_names:
    cb[tr_b[u]["cond"]].append(tr_beta[u])
prior = {c: float(np.median(v)) for c, v in cb.items()}
gp = float(np.median(list(tr_beta.values())))
te_beta = {u: prior.get(te_b[u]["cond"], gp) for u in te_names}

if COMMON_BETA:
    # one shared beta for every training and test unit -> the physics label becomes a
    # single common reparametrisation of tau, exactly as consistent across the fleet
    # as the linear label is.
    tr_beta = {u: gp for u in tr_names}
    te_beta = {u: gp for u in te_names}
    print(f"  [COMMON BETA MODE] every unit uses beta = {gp:.3f}", flush=True)

print(f"  ratio (from 11 training bearings) = {ratio:.3f}")
print(f"  training betas: " + ", ".join(f"{u.replace('Bearing','')}={tr_beta[u]:.2f}"
                                        for u in tr_names))
print(f"  condition priors: " + ", ".join(f"{c}:{b:.2f}" for c, b in sorted(prior.items())))
for u in te_names:
    print(f"    test {u:<12} n={len(te_b[u]['rms']):>5} cond={te_b[u]['cond']} "
          f"beta_prior={te_beta[u]:.2f}", flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.test_unit, p.gamma, p.arch, p.seed))
    print(f"\nresuming: {len(done)} rows", flush=True)

t0 = time.time()
for gamma in GAMMAS:
    Xs, ys_ = [], []
    for u in tr_names:
        g = blend(fl.y_power(fl.TAU_FINE, tr_beta[u]), gamma)
        fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
        d = pv.build_dataset_v2(tr_hi[u], fns, WIN, include_tau=False,
                                split=None, extra="bearing")
        Xs.append(d["X"])
        ys_.append(d["blend"])
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys_)

    tds, tgr = {}, {}
    for u in te_names:
        g = blend(fl.y_power(fl.TAU_FINE, te_beta[u]), gamma)
        fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
        tds[u] = pv.build_dataset_v2(te_hi[u], fns, WIN, include_tau=False,
                                     split=None, extra="bearing")
        tgr[u] = {"blend": g}

    for arch in ARCHS:
        for seed in SEEDS:
            if all((u, gamma, arch, seed) in done for u in te_names):
                continue
            ts = time.time()
            net = fl.train_net(Xtr, ytr, arch=arch, seed=seed, epochs=EPOCHS,
                               threads=THREADS)
            tt = time.time() - ts
            rows = []
            for u in te_names:
                m, _, _ = pv.evaluate_v2(net, tds[u]["X"], tds[u]["tau"],
                                         tds[u]["y_obs"], "blend", tgr[u],
                                         total_cycles=len(te_b[u]["rms"]))
                rows.append(dict(test_unit=u, cond=te_b[u]["cond"],
                                 beta_prior=te_beta[u], gamma=gamma, arch=arch,
                                 seed=seed, n_train=len(Xtr),
                                 n_train_units=len(tr_names),
                                 train_secs=round(tt, 1), **m))
            pd.DataFrame(rows).to_csv(OUT, mode="a",
                                      header=not os.path.exists(OUT), index=False)
            print(f"  g={gamma:<5} {arch:<5} s{seed:<5} train={tt:6.1f}s  "
                  f"mean rmse_tau={np.mean([r['rmse_tau'] for r in rows]):.4f}  "
                  f"beats no-skill {sum(r['beats_noskill'] for r in rows)}/{len(rows)}",
                  flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

d = pd.read_csv(OUT)
fl.banner("V9: 6 held-out Learning_set bearings, trained on 11 units")
print(f"  {'unit':<12}{'CVI':>7}  " + "".join(f"g={g:<7}" for g in GAMMAS)
      + f"{'g*':>6}{'g=.75 v lin':>13}{'skill@g*':>10}")
rows = []
for u in sorted(d.test_unit.unique()):
    s = d[d.test_unit == u]
    p = s.groupby("gamma").rmse_tau.mean()
    if len(p) < len(GAMMAS):
        continue
    sk = s.groupby("gamma").skill_score.mean()
    rows.append(dict(unit=u, gamma_star=float(p.idxmin()),
                     g075=fl.improvement(p.loc[0.0], p.loc[0.75]),
                     g1=fl.improvement(p.loc[0.0], p.loc[1.0]),
                     best=fl.improvement(p.loc[0.0], p.min()),
                     skill_best=float(sk.loc[p.idxmin()])))
    print(f"  {u:<12}{fl.compute_CVI(fl.y_power, fl.TAU, beta=s.beta_prior.iloc[0]):7.2f}  "
          + "".join(f"{p.loc[g]:<9.4f}" for g in GAMMAS)
          + f"{rows[-1]['gamma_star']:6.2f}{rows[-1]['g075']:+12.1f}%"
          + f"{rows[-1]['skill_best']:+10.3f}")
if rows:
    r = pd.DataFrame(rows)
    fl.save_csv(r, "v9_summary.csv")
    from scipy.stats import wilcoxon
    print(f"\n  gamma=0.75 vs linear : mean {r.g075.mean():+.1f}%  "
          f"positive {(r.g075 > 0).sum()}/{len(r)}  p={wilcoxon(r.g075).pvalue:.3f}")
    print(f"  gamma=1    vs linear : mean {r.g1.mean():+.1f}%  "
          f"positive {(r.g1 > 0).sum()}/{len(r)}  p={wilcoxon(r.g1).pvalue:.3f}")
    print("  frac beating no-skill by gamma:",
          d.groupby("gamma").beats_noskill.mean().round(2).to_dict())
    print("\n  COMPARE V3 (6 training units): gamma=0.75 mean -1.0%, p=0.90; "
          "beats no-skill 0.73 at g=0.75")
