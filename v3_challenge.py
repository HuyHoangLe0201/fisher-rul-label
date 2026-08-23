"""
V3 — the canonical IEEE PHM 2012 protocol, with the blend family.

Train on the pooled windows of the 6 PRONOSTIA Learning_set bearings; test on the
11 Full_Test_Set bearings, whose complete run-to-failure records give ground-truth
tau. Nothing from any test bearing enters calibration:
  * failure ratio from the Learning_set only
  * beta for a test bearing = median NLS beta of the Learning_set bearings in the
    SAME operating condition  (the deployable fleet prior)
  * training bearings keep their own NLS beta (historical units, full records)

Because the training set is fixed, ONE model per (gamma, arch, seed) serves all 11
test bearings, so this costs 5 x n_seeds x n_archs trainings, not 11x that.

usage:  python v3_challenge.py [archs] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

try:
    import pod_shim  # noqa: F401   (present on the GPU pod; harmless locally)
except Exception:
    pass

import fisher_lab as fl
import protocol_v2 as pv

ARCHS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lstm"]
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 7, 13]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
THREADS = int(os.environ.get("FL_THREADS", "6"))

OUT = os.path.join(fl.RESULT_DIR, "v3_runs.csv")
WIN = fl.BEARING_WIN
fl.banner(f"V3 challenge protocol  archs={ARCHS} seeds={SEEDS} epochs={EPOCHS} "
          f"device={fl.DEVICE}")


# Paris' law admits beta = m/(m-2) in [2, 5] for m in [2.5, 4]. Unconstrained NLS on
# the envelope health indicator returns 14-110, which is outside the physics AND makes
# the label numerically degenerate: 1 - tau^110 is exactly 1.0 in float64 for tau<0.72,
# so the label carries no recoverable information about early life. Set FL_BETA_CLAMP
# to restrict the fit to the admissible range.
_CLAMP = os.environ.get("FL_BETA_CLAMP")
BETA_CLAMP = tuple(float(x) for x in _CLAMP.split(",")) if _CLAMP else None


def nls_beta(hi, lo=0.2, hi_b=120.0, n=240):
    tau = np.linspace(0.0, 1.0, len(hi))
    if BETA_CLAMP:
        lo, hi_b = BETA_CLAMP
    grid = np.geomspace(lo, hi_b, n)
    return float(grid[int(np.argmin([float(np.sum((fl.y_power(tau, b) - hi) ** 2))
                                     for b in grid]))])


def blend(ys, gamma):
    return (1.0 - gamma) * (1.0 - fl.TAU_FINE) + gamma * ys


# ---------------------------------------------------------------- train side --
train_b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
train_names = sorted(train_b)
ratio = pv.calibrate_failure_ratio([train_b[u]["rms"] for u in train_names])
train_hi = {u: pv.deployable_hi(train_b[u]["rms"], ratio) for u in train_names}
train_beta = {u: nls_beta(train_hi[u]) for u in train_names}

from collections import defaultdict
cond_beta = defaultdict(list)
for u in train_names:
    cond_beta[train_b[u]["cond"]].append(train_beta[u])
prior = {c: float(np.median(v)) for c, v in cond_beta.items()}
global_prior = float(np.median(list(train_beta.values())))

print(f"  failure ratio (Learning_set) = {ratio:.3f}")
for u in train_names:
    print(f"    {u:<12} beta={train_beta[u]:7.2f}  cond={train_b[u]['cond']}")
print(f"  fleet prior per condition: "
      + ", ".join(f"{c}:{b:.2f}" for c, b in sorted(prior.items())), flush=True)

# ----------------------------------------------------------------- test side --
test_b = fl.load_bearing_set(fl.PRONOSTIA_FULL)
test_names = sorted(test_b)
test_hi = {u: pv.deployable_hi(test_b[u]["rms"], ratio) for u in test_names}
test_beta = {u: prior.get(test_b[u]["cond"], global_prior) for u in test_names}
print(f"\n  {len(test_names)} test bearings:")
for u in test_names:
    print(f"    {u:<12} n={len(test_b[u]['rms']):>5} cond={test_b[u]['cond']} "
          f"beta_prior={test_beta[u]:6.2f} "
          f"CVI={fl.compute_CVI(fl.y_power, fl.TAU, beta=test_beta[u]):6.2f}",
          flush=True)

done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.test_unit, p.gamma, p.arch, p.seed))
    print(f"\nresuming: {len(done)} rows on disk", flush=True)

t0 = time.time()
for gamma in GAMMAS:
    # training data for this gamma
    Xs, ys_ = [], []
    for u in train_names:
        g = blend(fl.y_power(fl.TAU_FINE, train_beta[u]), gamma)
        fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
        d = pv.build_dataset_v2(train_hi[u], fns, WIN, include_tau=False,
                                split=None, extra="bearing")
        Xs.append(d["X"])
        ys_.append(d["blend"])
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys_)

    # test datasets for this gamma (label built from the fleet prior)
    tds, tgr = {}, {}
    for u in test_names:
        g = blend(fl.y_power(fl.TAU_FINE, test_beta[u]), gamma)
        fns = {"blend": (lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g))}
        tds[u] = pv.build_dataset_v2(test_hi[u], fns, WIN, include_tau=False,
                                     split=None, extra="bearing")
        tgr[u] = {"blend": g}

    for arch in ARCHS:
        for seed in SEEDS:
            if all((u, gamma, arch, seed) in done for u in test_names):
                continue
            ts = time.time()
            net = fl.train_net(Xtr, ytr, arch=arch, seed=seed, epochs=EPOCHS,
                               threads=THREADS)
            tt = time.time() - ts
            rows = []
            for u in test_names:
                if (u, gamma, arch, seed) in done:
                    continue
                m, _, _ = pv.evaluate_v2(net, tds[u]["X"], tds[u]["tau"],
                                         tds[u]["y_obs"], "blend", tgr[u],
                                         total_cycles=len(test_b[u]["rms"]))
                rows.append(dict(test_unit=u, cond=test_b[u]["cond"],
                                 beta_prior=test_beta[u],
                                 CVI=fl.compute_CVI(fl.y_power, fl.TAU,
                                                    beta=test_beta[u]),
                                 gamma=gamma, arch=arch, seed=seed,
                                 n_train=len(Xtr), train_secs=round(tt, 1), **m))
            if rows:
                pd.DataFrame(rows).to_csv(OUT, mode="a",
                                          header=not os.path.exists(OUT),
                                          index=False)
            nb = sum(r["beats_noskill"] for r in rows)
            print(f"  g={gamma:<5} {arch:<5} s{seed:<5} train={tt:6.1f}s  "
                  f"mean rmse_tau={np.mean([r['rmse_tau'] for r in rows]):.4f}  "
                  f"beats no-skill {nb}/{len(rows)}", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
d = pd.read_csv(OUT)
fl.banner("V3: 11 held-out bearings, challenge protocol, fleet prior")
print(f"  {'unit':<12}{'cond':>5}{'CVI':>7}  " + "".join(f"g={g:<7}" for g in GAMMAS)
      + f"{'g*':>6}{'g=.75 v lin':>13}")
rows = []
for u in sorted(d.test_unit.unique()):
    s = d[d.test_unit == u]
    p = s.groupby("gamma").rmse_tau.mean()
    if len(p) < len(GAMMAS):
        continue
    rows.append(dict(unit=u, cond=s.cond.iloc[0], CVI=s.CVI.iloc[0],
                     gamma_star=float(p.idxmin()),
                     g075=fl.improvement(p.loc[0.0], p.loc[0.75]),
                     g1=fl.improvement(p.loc[0.0], p.loc[1.0]),
                     best=fl.improvement(p.loc[0.0], p.min())))
    print(f"  {u:<12}{s.cond.iloc[0]:>5}{s.CVI.iloc[0]:7.2f}  "
          + "".join(f"{p.loc[g]:<9.4f}" for g in GAMMAS)
          + f"{rows[-1]['gamma_star']:6.2f}{rows[-1]['g075']:+12.1f}%")
if rows:
    r = pd.DataFrame(rows)
    fl.save_csv(r, "v3_summary.csv")
    from scipy.stats import wilcoxon
    print(f"\n  gamma=0.75 vs linear : mean {r.g075.mean():+.1f}%  "
          f"positive {(r.g075 > 0).sum()}/{len(r)}")
    print(f"  gamma=1    vs linear : mean {r.g1.mean():+.1f}%  "
          f"positive {(r.g1 > 0).sum()}/{len(r)}")
    if len(r) >= 6:
        print(f"  Wilcoxon g0.75 vs 0 : p={wilcoxon(r.g075).pvalue:.4f}   "
              f"g0.75 vs g1: p={wilcoxon(r.g075, r.g1).pvalue:.4f}")
    print("  frac beating no-skill:",
          d.groupby("gamma").beats_noskill.mean().round(2).to_dict())
