"""
V17 — the controlled heteroscedastic simulation requested in R1.5, done correctly.

R1.5 asks: set the observation noise to grow with lifespan, then compare
    (a) linear labelling, (b) true physical labelling, (c) Fisher-optimal labelling.

Why the earlier attempt (E3) was void: it fed normalised time tau to the network as an
input channel, so the estimate was never limited by observation noise and the premise of
Theorem 1 never bound. Here tau is withheld.

Design. Fisher information is I(tau) = (dy*/dtau)^2 / sigma^2(tau). With power-law
degradation y* = 1 - tau^beta and sigma^2 = sigma0^2 (1 + c tau^2):
    c = 0   -> I ~ tau^(2beta-2), strongly concentrated late, and g* == y* (Corollary 1)
    c large -> the growing noise cancels part of that concentration, so g* moves away from
               y* and toward the linear label (Corollary 3)
So (b) and (c) coincide at c = 0 by construction -- that is the control -- and separate as
c grows. This is exactly the regime the Referee asks about.

Units are synthetic so the cross-unit transfer problem that dominates PRONOSTIA is absent:
40 training and 20 test trajectories share the same beta, so the signal-to-label map is
consistent and any difference between arms is attributable to the label alone.

usage:  python v17_synthetic.py [cs] [seeds] [epochs]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

CS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.0, 4.0, 16.0, 64.0]
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 7, 13]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40

BETA = 3.0
SIGMA0 = 0.03
N_TRAIN, N_TEST = 40, 20
LEN_LO, LEN_HI = 150, 350
WIN = 20
OUT = os.path.join(fl.RESULT_DIR, "v17_runs.csv")

fl.banner(f"V17 heteroscedastic simulation (R1.5)  beta={BETA} sigma0={SIGMA0} "
          f"c={CS} seeds={SEEDS} epochs={EPOCHS}")


def make_units(n, rng):
    """Run-to-failure trajectories: true state y*(tau) observed under sigma(tau)."""
    out = []
    for _ in range(n):
        T = int(rng.integers(LEN_LO, LEN_HI + 1))
        tau = np.linspace(0.0, 1.0, T)
        y = fl.y_power(tau, BETA)
        out.append(dict(tau=tau, y=y, T=T))
    return out


def observe(unit, c, rng):
    sd = SIGMA0 * np.sqrt(1.0 + c * unit["tau"] ** 2)
    return unit["y"] + rng.normal(0.0, sd)


def labels_for(c):
    """The three arms plus the mis-specified control, on the fl.TAU_FINE grid."""
    T = fl.TAU_FINE
    s2 = lambda t: fl.sigma2_growing(t, SIGMA0, c, 2.0)
    # Note: g* built assuming CONSTANT noise equals y* exactly (Corollary 1; verified to
    # max deviation 7.5e-06). The "physics" arm is therefore simultaneously the true
    # degradation curve and the mis-specified-noise control, so no fourth arm is needed.
    return {
        "linear": 1.0 - T,
        "physics": fl.y_power(T, BETA),
        "fisher": fl.fisher_label(fl.y_power, T, sigma2=s2, beta=BETA),
    }


def build(units, obs, grid):
    X, y, taus = [], [], []
    for u, o in zip(units, obs):
        d = np.diff(o, prepend=o[0])
        for i in range(WIN, len(o)):
            X.append(np.column_stack([o[i - WIN:i], d[i - WIN:i]]).astype(np.float32))
            y.append(np.interp(u["tau"][i], fl.TAU_FINE, grid))
            taus.append(u["tau"][i])
    return (np.stack(X), np.asarray(y, np.float32), np.asarray(taus, float))


done = set()
if os.path.exists(OUT):
    p = pd.read_csv(OUT)
    done = set(zip(p.c, p.label, p.seed))
    print(f"resuming: {len(done)} rows\n", flush=True)

t0 = time.time()
for c in CS:
    grids = labels_for(c)
    sep = fl.rmse(grids["fisher"], grids["physics"])
    print(f"--- c={c:<5}  ||g*-y*||_2 = {sep:.4f}   "
          f"max|g*-y*| = {np.abs(grids['fisher']-grids['physics']).max():.4f}", flush=True)

    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        tr_u, te_u = make_units(N_TRAIN, rng), make_units(N_TEST, rng)
        tr_o = [observe(u, c, rng) for u in tr_u]
        te_o = [observe(u, c, rng) for u in te_u]

        for name in ("linear", "physics", "fisher"):
            if (c, name, seed) in done:
                continue
            ts = time.time()
            Xtr, ytr, _ = build(tr_u, tr_o, grids[name])
            net = fl.train_net(Xtr, ytr, arch="lstm", seed=seed, epochs=EPOCHS,
                               threads=6)
            # evaluate per held-out unit, then average
            rt, rl, bn = [], [], []
            for u, o in zip(te_u, te_o):
                Xte, yte, tte = build([u], [o], grids[name])
                m, _, _ = pv.evaluate_v2(net, Xte, tte, yte, name,
                                         {name: grids[name]}, total_cycles=u["T"])
                rt.append(m["rmse_tau"])
                rl.append(m["rmse_label"])
                bn.append(m["beats_noskill"])
            ns = pv.no_skill(np.linspace(WIN / LEN_HI, 1.0, 200))["constant_mid"]
            row = dict(c=c, label=name, seed=seed, sep_from_physics=sep,
                       rmse_tau=float(np.mean(rt)), rmse_label=float(np.mean(rl)),
                       noskill=ns, beats_frac=float(np.mean(bn)),
                       n_train=len(Xtr), secs=round(time.time() - ts, 1))
            pd.DataFrame([row]).to_csv(OUT, mode="a",
                                       header=not os.path.exists(OUT), index=False)
            print(f"    {name:<18} s{seed:<5} rmse_tau={row['rmse_tau']:.4f} "
                  f"rmse_label={row['rmse_label']:.4f} beats={row['beats_frac']*100:.0f}% "
                  f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
d = pd.read_csv(OUT)
fl.banner("V17: does the Fisher label beat the true physics curve under growing noise?")
print(f"  {'c':>6}{'||g*-y*||':>11}{'linear':>10}{'physics':>10}{'fisher':>10}"
      f"{'g* vs y*':>11}{'g* vs lin':>11}")
for c in sorted(d.c.unique()):
    s = d[d.c == c].groupby("label").rmse_tau.mean()
    if not {"linear", "physics", "fisher"} <= set(s.index):
        continue
    sep = d[d.c == c].sep_from_physics.iloc[0]
    print(f"  {c:>6.0f}{sep:>11.4f}{s['linear']:>10.4f}{s['physics']:>10.4f}"
          f"{s['fisher']:>10.4f}"
          f"{fl.improvement(s['physics'], s['fisher']):>+10.1f}%"
          f"{fl.improvement(s['linear'], s['fisher']):>+10.1f}%")
print(f"\n  no-skill reference = {d.noskill.iloc[0]:.4f}")
print("  control: at c=0 the Fisher and physics labels are identical by Corollary 1,")
print("  so 'g* vs y*' must be ~0 there; any effect at c>0 is the heteroscedastic gain.")
print("  the 'physics' column is also the mis-specified-noise control, since g* built on a")
print("  constant-noise assumption equals y* exactly, so 'g* vs y*' is precisely the gain")
print("  attributable to modelling the noise growth.")

from scipy.stats import wilcoxon
pairs = []
for c in sorted(d.c.unique()):
    if c == 0:
        continue
    s = d[d.c == c]
    a = s[s.label == "physics"].sort_values("seed").rmse_tau.to_numpy()
    b = s[s.label == "fisher"].sort_values("seed").rmse_tau.to_numpy()
    if len(a) == len(b) and len(a):
        pairs.extend(a - b)
if len(pairs) >= 5:
    print(f"\n  paired test over all c>0 (physics - fisher, n={len(pairs)}): "
          f"mean {np.mean(pairs):+.5f}, Wilcoxon p={wilcoxon(pairs).pvalue:.4f}")
