"""
V31 -- the controlled heteroscedastic simulation of Section 7.2 (v17) with a fourth arm whose
target is built from the full Fisher information of the observation, and with the error of
every held-out trajectory recorded so that the comparison can be resampled by trajectory.

Equation (7) of the paper is the information carried by the LEVEL of the signal,
    I_level(tau) = (dy*/dtau)^2 / sigma^2(tau).
A Gaussian observation whose variance changes with tau also carries information through its
SPREAD, and the Fisher information of N(y*(tau), sigma^2(tau)) about tau is
    I_full(tau) = (dy*/dtau)^2 / sigma^2(tau) + (1/2) (d ln sigma^2 / dtau)^2 .
With sigma^2 = sigma0^2 (1 + c tau^2) the second term is 2 c^2 tau^2 / (1 + c tau^2)^2; it does
not scale with 1/sigma0^2, it vanishes at c = 0, and at large c it dominates early life,
where the level term vanishes. The network sees a window of 20 observations and their first
differences, so the spread of the signal is available to it.

Arms, all scored by the label-invariant error (prediction inverted through its own target):
    (a) linear        g = 1 - tau
    (b) physics       g = y*(tau), the degradation curve (= g* under constant noise)
    (c) fisher        g* from I_level, as in v17 and Table 7
    (d) fisher_full   g* from I_full
Data, seeds, network and schedule are those of v17, so arms (a)-(c) repeat the v17 runs; the
script reports how closely they reproduce them.

Writes
    results/v31_runs.csv    one row per (c, arm, seed): the mean over held-out trajectories
    results/v31_units.csv   one row per (c, arm, seed, held-out trajectory)

usage:  python v31_full_fisher.py [cs] [seeds] [epochs] [arms]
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
ARMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["linear", "physics", "fisher",
                                                          "fisher_full"]

BETA = 3.0
SIGMA0 = 0.03
N_TRAIN, N_TEST = 40, 20
LEN_LO, LEN_HI = 150, 350
WIN = 20
OUT = os.path.join(fl.RESULT_DIR, "v31_runs.csv")
OUT_UNITS = os.path.join(fl.RESULT_DIR, "v31_units.csv")

fl.banner(f"V31 heteroscedastic simulation with the full Fisher information  beta={BETA} "
          f"sigma0={SIGMA0} c={CS} seeds={SEEDS} epochs={EPOCHS} arms={ARMS}")


def make_units(n, rng):
    """Run-to-failure trajectories: true state y*(tau) observed under sigma(tau) (as v17)."""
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


def full_information(c):
    """I_full on the fl.TAU_FINE grid: the level term of (7) plus the spread term."""
    T = fl.TAU_FINE
    s2 = lambda t: fl.sigma2_growing(t, SIGMA0, c, 2.0)
    level = fl.fisher_info(fl.y_power, T, sigma2=s2, beta=BETA)
    spread = 0.5 * np.gradient(np.log(s2(T)), T) ** 2
    return level, spread


def labels_for(c):
    """The four arms on the fl.TAU_FINE grid."""
    T = fl.TAU_FINE
    s2 = lambda t: fl.sigma2_growing(t, SIGMA0, c, 2.0)
    level, spread = full_information(c)
    return {
        "linear": 1.0 - T,
        "physics": fl.y_power(T, BETA),
        "fisher": fl.fisher_label(fl.y_power, T, sigma2=s2, beta=BETA),
        "fisher_full": fl.fisher_label_from_I(level + spread, T),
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
    level, spread = full_information(c)
    sep = fl.rmse(grids["fisher"], grids["physics"])
    sep_full = fl.rmse(grids["fisher_full"], grids["physics"])
    shift = fl.rmse(grids["fisher_full"], grids["fisher"])
    cross = fl.TAU_FINE[np.argmax((level >= spread) & (fl.TAU_FINE > 0))] if c > 0 else 0.0
    print(f"--- c={c:<5}  ||g*-y*|| = {sep:.4f}  ||g*_full-y*|| = {sep_full:.4f}  "
          f"||g*_full-g*|| = {shift:.4f}   spread term exceeds level term for tau < "
          f"{cross:.3f}", flush=True)

    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        tr_u, te_u = make_units(N_TRAIN, rng), make_units(N_TEST, rng)
        tr_o = [observe(u, c, rng) for u in tr_u]
        te_o = [observe(u, c, rng) for u in te_u]

        for name in ARMS:
            if (c, name, seed) in done:
                continue
            ts = time.time()
            Xtr, ytr, _ = build(tr_u, tr_o, grids[name])
            net = fl.train_net(Xtr, ytr, arch="lstm", seed=seed, epochs=EPOCHS,
                               threads=6)
            units = []
            for k, (u, o) in enumerate(zip(te_u, te_o)):
                Xte, yte, tte = build([u], [o], grids[name])
                m, _, _ = pv.evaluate_v2(net, Xte, tte, yte, name,
                                         {name: grids[name]}, total_cycles=u["T"])
                units.append(dict(c=c, label=name, seed=seed, unit=k, T=u["T"],
                                  rmse_tau=m["rmse_tau"], rmse_label=m["rmse_label"],
                                  bias_tau=m["bias_tau"], beats=m["beats_noskill"]))
            u = pd.DataFrame(units)
            ns = pv.no_skill(np.linspace(WIN / LEN_HI, 1.0, 200))["constant_mid"]
            row = dict(c=c, label=name, seed=seed, sep_from_physics=fl.rmse(grids[name],
                                                                             grids["physics"]),
                       rmse_tau=float(u.rmse_tau.mean()), rmse_label=float(u.rmse_label.mean()),
                       noskill=ns, beats_frac=float(u.beats.mean()),
                       n_train=len(Xtr), secs=round(time.time() - ts, 1))
            u.to_csv(OUT_UNITS, mode="a", header=not os.path.exists(OUT_UNITS), index=False)
            pd.DataFrame([row]).to_csv(OUT, mode="a",
                                       header=not os.path.exists(OUT), index=False)
            print(f"    {name:<12} s{seed:<4} rmse_tau={row['rmse_tau']:.4f} "
                  f"rmse_label={row['rmse_label']:.4f} beats={row['beats_frac']*100:.0f}% "
                  f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ------------------------------------------------------------------ summary --
d = pd.read_csv(OUT)
fl.banner("V31: label-invariant error by arm, mean over three seeds")
arms = [a for a in ("linear", "physics", "fisher", "fisher_full") if a in set(d.label)]
print(f"  {'c':>5}" + "".join(f"{a:>13}" for a in arms))
for c in sorted(d.c.unique()):
    s = d[d.c == c].groupby("label").rmse_tau.mean()
    print(f"  {c:>5.0f}" + "".join(f"{s.get(a, np.nan):>13.4f}" for a in arms))

v17 = os.path.join(fl.RESULT_DIR, "v17_runs.csv")
if os.path.exists(v17):
    old = pd.read_csv(v17).set_index(["c", "label", "seed"]).rmse_tau
    new = d.set_index(["c", "label", "seed"]).rmse_tau
    common = old.index.intersection(new.index)
    if len(common):
        diff = (new[common] - old[common]).abs()
        print(f"\n  reproduction of v17 on {len(common)} common runs: largest difference "
              f"{diff.max():.2e}")
