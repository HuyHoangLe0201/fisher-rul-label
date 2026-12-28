"""
V35 -- intervals for the differences the paper reports, from resampling the units scored.

C-MAPSS. The error of a horizon is the mean over the three seeds of the root-mean-square error
over the test engines, as in Tables 6 and 8. Resampling the test engines with replacement (the
same draw for every seed and for both horizons of a comparison, so that the comparison stays
paired) gives the distribution of the difference between two horizons that comes from which
engines happen to be in the test set; the spread between seeds is reported separately in the
tables. Reads the per-engine predictions of v32 (and of v16b for the target without a horizon).

Simulation (Section 7.2). The error of an arm is the mean over the held-out trajectories of
each trajectory's label-invariant error, averaged over the three seeds, as in Table 5. The
held-out trajectories are resampled within each seed. Reads v31_units.csv.

Each row gives the two errors, the difference (first minus second) and the gain of the first
over the second, 100 (second - first) / second, each with its 95% percentile interval, and the
share of resamples in which the first is lower. For the simulation it also gives the margin by
which the linear target is below the better of the targets compared with it,
100 (min(others) / linear - 1), the form in which Section 7.2 states it.

Writes results/v35_bootstrap.csv.

usage:  python v35_unit_bootstrap.py [B]
"""
import os
import sys

import numpy as np
import pandas as pd

import fisher_lab as fl

RES = fl.RESULT_DIR
# 100 000 resamples, drawn in blocks of 10 000 to bound the memory; with fewer, the ends of a
# 95% interval move by a few tenths of a per cent between generators
B = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
BLOCK = 10000
NONE = float("inf")


def cmapss_predictions(fd):
    """Per-engine squared errors, columns (rmax, seed), engines in a common order."""
    parts = []
    p = os.path.join(RES, "v32_%s_predictions.csv" % fd)
    if os.path.exists(p):
        parts.append(pd.read_csv(p))
    p = os.path.join(RES, "v16b_%s_uncapped_predictions.csv" % fd)
    if os.path.exists(p):
        d = pd.read_csv(p)
        d["rmax"] = NONE
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True).drop_duplicates(["rmax", "seed", "unit"])
    d["se"] = (d.pred - d.rul_true) ** 2
    return d.pivot_table(index="unit", columns=["rmax", "seed"], values="se")


def cmapss_draws(se, hs, rng):
    """Seed-mean RMSE of each horizon in hs, on the full set and on B paired resamples."""
    seeds = sorted(set.intersection(*[set(se[h].columns) for h in hs]))
    mats = [se[h][seeds].to_numpy() for h in hs]
    n = len(mats[0])
    full = [float(np.mean(np.sqrt(M.mean(axis=0)))) for M in mats]
    draws = [[] for _ in mats]
    for start in range(0, B, BLOCK):
        idx = rng.integers(0, n, size=(min(BLOCK, B - start), n))
        for k, M in enumerate(mats):
            draws[k].append(np.sqrt(M[idx].mean(axis=1)).mean(axis=1))
    return full, [np.concatenate(d) for d in draws], len(seeds), n


def sim_draws(u, c, arms, rng):
    """Mean label-invariant error of each arm, on the full set and on B resamples of the
    held-out trajectories within each seed (the same draw for every arm)."""
    s = u[u.c == c]
    tabs = [s[s.label == a].set_index(["seed", "unit"]).rmse_tau for a in arms]
    common = tabs[0].index
    for t in tabs[1:]:
        common = common.intersection(t.index)
    seeds = sorted({k[0] for k in common})
    full = [float(t[common].mean()) for t in tabs]
    draws = [np.zeros(B) for _ in arms]
    for sd in seeds:
        xs = [t[common][sd].to_numpy() for t in tabs]
        for start in range(0, B, BLOCK):
            m = min(BLOCK, B - start)
            idx = rng.integers(0, len(xs[0]), size=(m, len(xs[0])))
            for k, x in enumerate(xs):
                draws[k][start:start + m] += x[idx].mean(axis=1) / len(seeds)
    return full, draws, len(seeds), len(common)


def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def pair_row(kind, where, a, b, ea, eb, da, db, ns, n):
    d, g = da - db, 100 * (db - da) / db
    r = dict(kind=kind, where=where, first=a, second=b, err_first=ea, err_second=eb,
             diff=ea - eb, gain=100 * (eb - ea) / eb, first_lower=float(np.mean(d < 0)),
             seeds=ns, units=n, B=B)
    r["diff_lo"], r["diff_hi"] = interval(d)
    r["gain_lo"], r["gain_hi"] = interval(g)
    print("  %-6s %-6s %-11s vs %-11s %8.4f %8.4f  diff %+8.4f [%+8.4f, %+8.4f]  "
          "gain %+6.1f%% [%+6.1f, %+6.1f]  first lower in %5.1f%%  (%d seeds, %d units)"
          % (kind, where, a, b, ea, eb, r["diff"], r["diff_lo"], r["diff_hi"], r["gain"],
             r["gain_lo"], r["gain_hi"], 100 * r["first_lower"], ns, n))
    return r


def main():
    rng = np.random.default_rng(20261014)
    rows = []
    name = lambda x: "none" if x == NONE else "%g" % x
    # C-MAPSS, LSTM: the comparisons of Sections 7.3 and 7.4 and of Table 8
    pairs = {"FD001": [(125.0, 250.0), (125.0, NONE), (121.0, 125.0)],
             "FD003": [],
             "FD002": [(175.0, 125.0), (145.0, 125.0), (145.0, 175.0)],
             "FD004": [(145.0, 125.0), (143.0, 125.0), (143.0, 145.0)]}
    extra = os.path.join(RES, "v34_horizons.csv")
    if os.path.exists(extra):
        h = pd.read_csv(extra)
        for _, r in h[h.eps_from == "matched"].iterrows():
            mid, best = float(r.mid), float(r.best_h)
            for p in [(mid, 125.0)] + ([(mid, best)] if best not in (125.0, mid) else []):
                if p not in pairs[r.fd]:
                    pairs[r.fd].append(p)
    for fd, ps in pairs.items():
        se = cmapss_predictions(fd)
        if se is None:
            continue
        have = set(se.columns.get_level_values(0))
        for a, b in ps:
            if a in have and b in have and a != b:
                full, draws, ns, n = cmapss_draws(se, [a, b], rng)
                rows.append(pair_row("cmapss", fd, name(a), name(b), full[0], full[1],
                                     draws[0], draws[1], ns, n))
    # the simulation of Section 7.2
    p = os.path.join(RES, "v31_units.csv")
    if os.path.exists(p):
        u = pd.read_csv(p)
        arms = ["linear", "physics", "fisher", "fisher_full"]
        for c in sorted(u.c.unique()):
            have = [a for a in arms if a in set(u[u.c == c].label)]
            if len(have) < 2:
                continue
            full, draws, ns, n = sim_draws(u, c, have, rng)
            F = dict(zip(have, full))
            D = dict(zip(have, draws))
            for a, b in (("fisher", "physics"), ("fisher_full", "fisher"),
                         ("fisher_full", "physics")):
                if a in F and b in F:
                    rows.append(pair_row("sim", "c=%g" % c, a, b, F[a], F[b], D[a], D[b],
                                         ns, n))
            others = [a for a in ("physics", "fisher", "fisher_full") if a in F]
            if "linear" in F and others:
                m_full = 100 * (min(F[a] for a in others) / F["linear"] - 1)
                m = 100 * (np.min(np.stack([D[a] for a in others]), axis=0) / D["linear"] - 1)
                lo, hi = interval(m)
                rows.append(dict(kind="sim", where="c=%g" % c, first="linear",
                                 second="best of " + "+".join(others), err_first=F["linear"],
                                 err_second=min(F[a] for a in others), margin=m_full,
                                 margin_lo=lo, margin_hi=hi, seeds=ns, units=n, B=B))
                print("  sim    c=%-4g linear below the best of %s by %.1f%% [%.1f, %.1f]"
                      % (c, "+".join(others), m_full, lo, hi))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "v35_bootstrap.csv"), index=False)


if __name__ == "__main__":
    main()
