"""
V10 — does the number of training units moderate the label effect?

V3 (6 training units) found gamma=0.75 worth -1.0% (p=0.90); V9 (11 training units)
found -21.2% with a monotone degradation on 6/6 units (rho=+0.833, p=0.031). But V3
and V9 differ in training set, test set AND unit count at the same time, so that
comparison is confounded.

Here the TEST SET IS FIXED (the 6 Learning_set bearings) and only the number of
training units drawn from Full_Test_Set varies: k = 3, 6, 11. For k < 11 two disjoint
random subsets are used so the result is not one lucky draw.

If the label effect strengthens with k, fleet size is the moderator and the finding is
an interaction, not a null. If it does not, V9 was a test-set property.
"""
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 7, 13]
EPOCHS = 40
CLAMP = (2.0, 5.0)
WIN = fl.BEARING_WIN
OUT = os.path.join(fl.RESULT_DIR, "v10_runs.csv")

# (k, subset_id, [units])  -- subsets fixed here so the run is reproducible
POOL_SEED = 20260731
fl.banner("V10 fleet-size moderation: test set fixed (6 Learning_set bearings)")


def nls_beta(hi):
    tau = np.linspace(0.0, 1.0, len(hi))
    grid = np.geomspace(CLAMP[0], CLAMP[1], 240)
    return float(grid[int(np.argmin([float(np.sum((fl.y_power(tau, b) - hi) ** 2))
                                     for b in grid]))])


def blend(ys, gamma):
    return (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * ys


pool_b = fl.load_bearing_set(fl.PRONOSTIA_FULL)
test_b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
pool_names, test_names = sorted(pool_b), sorted(test_b)

rng = np.random.default_rng(POOL_SEED)
CONFIGS = []
for k in (3, 6):
    perm = list(rng.permutation(pool_names))
    CONFIGS.append((k, 0, perm[:k]))
    CONFIGS.append((k, 1, perm[k:2 * k]))
CONFIGS.append((11, 0, pool_names))
for k, sid, us in CONFIGS:
    print(f"  k={k:>2} subset{sid}: {[u.replace('Bearing','') for u in us]}", flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.k, p.subset, p.test_unit, p.gamma, p.seed))
    print(f"resuming: {len(done)} rows", flush=True)

t0 = time.time()
for k, sid, tr_names in CONFIGS:
    ratio = pv.calibrate_failure_ratio([pool_b[u]["rms"] for u in tr_names])
    tr_hi = {u: pv.deployable_hi(pool_b[u]["rms"], ratio) for u in tr_names}
    te_hi = {u: pv.deployable_hi(test_b[u]["rms"], ratio) for u in test_names}
    tr_beta = {u: nls_beta(tr_hi[u]) for u in tr_names}

    cb = defaultdict(list)
    for u in tr_names:
        cb[pool_b[u]["cond"]].append(tr_beta[u])
    prior = {c: float(np.median(v)) for c, v in cb.items()}
    gp = float(np.median(list(tr_beta.values())))
    te_beta = {u: prior.get(test_b[u]["cond"], gp) for u in test_names}

    print(f"\n=== k={k} subset{sid}  ratio={ratio:.2f}  "
          f"priors={{{', '.join(f'{c}:{b:.2f}' for c, b in sorted(prior.items()))}}}",
          flush=True)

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
        for u in test_names:
            g = blend(fl.y_power(fl.TAU_FINE, te_beta[u]), gamma)
            fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
            tds[u] = pv.build_dataset_v2(te_hi[u], fns, WIN, include_tau=False,
                                         split=None, extra="bearing")
            tgr[u] = {"blend": g}

        for seed in SEEDS:
            if all((k, sid, u, gamma, seed) in done for u in test_names):
                continue
            ts = time.time()
            net = fl.train_net(Xtr, ytr, arch="lstm", seed=seed, epochs=EPOCHS,
                               threads=6)
            tt = time.time() - ts
            rows = []
            for u in test_names:
                m, _, _ = pv.evaluate_v2(net, tds[u]["X"], tds[u]["tau"],
                                         tds[u]["y_obs"], "blend", tgr[u],
                                         total_cycles=len(test_b[u]["rms"]))
                rows.append(dict(k=k, subset=sid, test_unit=u, gamma=gamma,
                                 seed=seed, n_train=len(Xtr),
                                 train_secs=round(tt, 1), **m))
            pd.DataFrame(rows).to_csv(OUT, mode="a",
                                      header=not os.path.exists(OUT), index=False)
            print(f"    g={gamma:<5} s{seed:<5} {tt:6.1f}s  "
                  f"mean rmse_tau={np.mean([r['rmse_tau'] for r in rows]):.4f}  "
                  f"beats {sum(r['beats_noskill'] for r in rows)}/6", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
from scipy.stats import spearmanr

d = pd.read_csv(OUT)
fl.banner("V10: label effect vs number of training units (test set held fixed)")
print(f"  {'k':>3}{'subset':>7}{'linear beats':>14}{'skill@g0':>10}"
      + "".join(f"{f'g={g}':>9}" for g in GAMMAS)
      + f"{'g.75 v lin':>12}{'mean rho':>10}")
for (k, sid), s in d.groupby(["k", "subset"]):
    prof = s.groupby("gamma").rmse_tau.mean()
    eff, rhos = [], []
    for u in s.test_unit.unique():
        p = s[s.test_unit == u].groupby("gamma").rmse_tau.mean()
        eff.append(fl.improvement(p.loc[0.0], p.loc[0.75]))
        rhos.append(spearmanr(p.index.values, p.values).statistic)
    fr = s[s.gamma == 0.0].beats_noskill.astype(str).eq("True").mean()
    print(f"  {k:>3}{sid:>7}{fr*100:>13.0f}%{s[s.gamma==0.0].skill_score.mean():>+10.3f}"
          + "".join(f"{prof.loc[g]:>9.4f}" for g in GAMMAS)
          + f"{np.mean(eff):>+11.1f}%{np.mean(rhos):>+10.3f}")

print("\n  aggregated by k:")
for k, s in d.groupby("k"):
    eff, rhos = [], []
    for (sid, u), g in s.groupby(["subset", "test_unit"]):
        p = g.groupby("gamma").rmse_tau.mean()
        eff.append(fl.improvement(p.loc[0.0], p.loc[0.75]))
        rhos.append(spearmanr(p.index.values, p.values).statistic)
    fr = s[s.gamma == 0.0].beats_noskill.astype(str).eq("True").mean()
    print(f"    k={k:>2}  n_eval={len(eff):>2}  linear beats no-skill {fr*100:>3.0f}%  "
          f"gamma=0.75 effect {np.mean(eff):+6.1f}%  mean rho {np.mean(rhos):+.3f}  "
          f"rho>0 on {sum(1 for r in rhos if r>0)}/{len(rhos)}")
fl.save_csv(d, "v10_runs_copy.csv")
