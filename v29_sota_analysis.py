"""
V29 -- the label horizon under three architectures designed for C-MAPSS, and the horizon each
existing label design sets (round 2, R2-2.1 and R4.4).

Reads
  results/v16_<FD>_runs.csv            LSTM sweep of Table 6
  results/v27_<FD>_runs.csv            LSTM at the detected thresholds and at the horizon of (20)
  results/v26/<kernel>/v26_runs.csv    DCNN (Li et al. 2018), DAST (Zhang et al. 2022) and the
                                       Dual-Mixer (Fu et al. 2024), each under its published
                                       configuration, run as private Kaggle GPU kernels: the
                                       sweep kernels, and "plan" kernels that run each
                                       architecture at the horizon (20) predicts for it
and reports, for each architecture and subset:

  1. the error against the held-out official RUL at each swept horizon, mean and seed sd;
  2. at R_max = 125, the error against the RUL capped at 125, which is how the DCNN and DAST
     papers score, beside the values they publish; and (2c) for the Dual-Mixer, the
     normalised error over every window of every test engine, which is how its paper scores,
     beside the values it publishes, for its authors' code ("dmix") and its text
     ("dmix_text");
  3. the horizon of equation (20): solved with epsilon calibrated at each of the horizons
     90, 110, 125, 145 and 175, as Section 7.3 does for the LSTM, the range rounded outward
     to whole cycles and its midpoint taken; and the error at that horizon;
  4. the convention (125), the threshold detected by Asif et al. (2022), the horizon of (20)
     and the best swept horizon side by side: the rows of Table 8 (tab:thresholds);
  5. the spread over horizons within an architecture against the spread over the three
     architectures at a fixed horizon.

usage: python v29_sota_analysis.py
"""
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import cmapss as cm
import fisher_lab as fl

RES = fl.RESULT_DIR
PUBLISHED = {"dcnn": {"FD001": 12.61, "FD002": 22.36, "FD003": 12.64, "FD004": 23.31},
             "dast": {"FD001": 11.43, "FD002": 15.25, "FD003": 11.32, "FD004": 18.36}}
PUBLISHED["dastc"] = PUBLISHED["dast"]
# Dual-Mixer without the contrastive training: normalised RMSE over every window of every
# test engine, Table 4 of Fu et al. (2024), arXiv:2401.16462
PAPER_SCORE = {"FD001": 0.1041, "FD002": 0.1390, "FD003": 0.0887, "FD004": 0.1215}
DMIX = "dmix"
ASIF = {"FD001": 78.0, "FD002": 103.0, "FD003": 79.0, "FD004": 87.0}
# the LSTM's horizon of (20), as Section 7.3 states it and v27 runs it
LSTM_DERIVED = {"FD001": 121.0, "FD002": 145.0, "FD003": 125.0, "FD004": 143.0}
FDS = ("FD001", "FD003", "FD002", "FD004")       # one operating condition, then six
CALIB = (90.0, 110.0, 125.0, 145.0, 175.0)
# DAST as its authors' public code has it (v26 "dastc"); "dast", the reading of the paper's
# text, is kept as a check (section 2b)
ARCHS = (("lstm", "LSTM"), ("dcnn", "DCNN"), ("dastc", "DAST"), (DMIX, "Dual-Mixer"))


def load_v26():
    parts = []
    for p in sorted(glob.glob(os.path.join(RES, "v26", "*", "v26_runs.csv"))):
        kernel = os.path.basename(os.path.dirname(p))
        if kernel == "pilot":
            continue
        d = pd.read_csv(p)
        d["kernel"] = kernel
        parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["fd", "model", "rmax", "seed", "rmse_true",
                                     "rmse_cap125", "kernel"])
    d = pd.concat(parts, ignore_index=True)
    dup = d.duplicated(["fd", "model", "rmax", "seed"])
    if dup.any():
        raise SystemExit("duplicate runs:\n%s" % d[dup][["fd", "model", "rmax", "seed"]])
    return d


def load_lstm():
    sweep, extra = [], []
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        d = pd.read_csv(os.path.join(RES, "v16_%s_runs.csv" % fd))
        d = d[d.rmax < 1e5].rename(columns={"rmse_cycles": "rmse_true"})
        d["model"] = "lstm"
        sweep.append(d[["fd", "model", "rmax", "seed", "rmse_true"]])
        p = os.path.join(RES, "v27_%s_runs.csv" % fd)
        if os.path.exists(p):
            e = pd.read_csv(p).rename(columns={"rmse_cycles": "rmse_true"})
            e["model"] = "lstm"
            extra.append(e[["fd", "model", "rmax", "seed", "rmse_true"]])
    return (pd.concat(sweep, ignore_index=True),
            pd.concat(extra, ignore_index=True) if extra else None)


def floor(rul, rmax):
    return float(np.sqrt(np.mean((rul - np.minimum(rul, rmax)) ** 2)))


def solve(rul, rmax, rmse):
    """Equation (20) solved for the optimum, epsilon calibrated at one horizon."""
    f0 = floor(rul, rmax)
    if rmse <= f0:
        return float("nan")
    eps = math.sqrt(rmse ** 2 - f0 ** 2) / rmax
    g = lambda x: eps ** 2 * x - float(np.mean(np.maximum(rul - x, 0.0)))
    return brentq(g, 1.0, 4 * float(rul.max()))


def cell(s, r):
    """Mean over seeds at horizon r, or nan."""
    return float(s.loc[r, "mean"]) if r in s.index else float("nan")


def main():
    v26 = load_v26()
    sweep26 = v26[~v26.kernel.str.contains("plan")]
    plan26 = v26[v26.kernel.str.contains("plan")]
    lstm, lstm_extra = load_lstm()
    grid = pd.concat([lstm, sweep26[["fd", "model", "rmax", "seed", "rmse_true"]]],
                     ignore_index=True)
    # the thresholds and derived horizons the LSTM was run at outside the sweep (v27); the
    # DCNN and DAST sweeps include the thresholds, and their derived horizons are the plan
    extra = pd.concat([x for x in (lstm_extra, plan26[["fd", "model", "rmax", "seed",
                                                         "rmse_true"]]) if x is not None],
                      ignore_index=True)
    summ = (grid.groupby(["model", "fd", "rmax"]).rmse_true.agg(["mean", "std", "count"])
            .reset_index())
    xsum = (extra.groupby(["model", "fd", "rmax"]).rmse_true.agg(["mean", "std", "count"])
            .reset_index())
    summ.to_csv(os.path.join(RES, "v29_summary.csv"), index=False)
    n = sweep26.groupby(["fd", "model", "rmax"]).seed.nunique()
    print("v26 sweep runs (DCNN, DAST, Dual-Mixer, and the variants checked): %d in %d cells, seeds per cell %s; plan runs: %d"
          % (len(sweep26), len(n), sorted(set(n.values)), len(plan26)))

    print("\n1. RMSE against the held-out official RUL, mean (sd) over seeds")
    for key, lab in ARCHS:
        for fd in FDS:
            s = summ[(summ.model == key) & (summ.fd == fd)]
            if not s.empty:
                print("  %-4s %s  %s" % (lab, fd, "  ".join(
                    "%g:%.2f(%.2f)" % (r.rmax, r["mean"], r["std"]) for _, r in s.iterrows())))

    print("\n2. At R_max = 125, against min(RUL, 125), as both papers score")
    for key in ("dcnn", "dast", "dastc"):
        for fd in FDS:
            s = sweep26[(sweep26.model == key) & (sweep26.fd == fd) & (sweep26.rmax == 125)]
            if not s.empty:
                m = s.rmse_cap125.mean()
                print("  %-4s %s  %.2f (sd %.2f, n=%d)  published %.2f  difference %+.2f"
                      % (key.upper(), fd, m, s.rmse_cap125.std(), len(s),
                         PUBLISHED[key][fd], m - PUBLISHED[key][fd]))

    print("\n2c. Dual-Mixer at R_max = 125, as its paper scores: normalised RMSE over all windows"
          " of the test engines")
    for key in ("dmix", "dmix_text"):
        for fd in FDS:
            s = v26[(v26.model == key) & (v26.fd == fd) & (v26.rmax == 125)]
            if not s.empty and "rmse_paper" in s:
                m = s.rmse_paper.mean()
                print("  %-9s %s  %.4f (sd %.4f, n=%d)  published %.4f  difference %+.6f"
                      " (%+.2f cycles at 126 per unit) | against min(RUL, 125) %.2f"
                      % (key, fd, m, s.rmse_paper.std(), len(s), PAPER_SCORE[fd],
                         m - PAPER_SCORE[fd], 126 * (m - PAPER_SCORE[fd]),
                         s.rmse_cap125.mean()))

    print("\n2b. DAST variants at R_max = 125, against min(RUL, 125) (results/v26_checks/)")
    chk = [pd.read_csv(q) for q in glob.glob(os.path.join(RES, "v26_checks", "*",
                                                          "v26_runs.csv"))]
    allv = pd.concat([v26] + chk, ignore_index=True)
    allv = allv[allv.model.str.startswith("dast") & (allv.rmax == 125)]
    print(allv.groupby(["fd", "model"]).rmse_cap125.agg(["mean", "std", "count"])
          .round(2).to_string())

    print("\n3-4. Horizons each approach sets, and the error at each")
    rows = []
    for key, lab in ARCHS:
        for fd in FDS:
            s = summ[(summ.model == key) & (summ.fd == fd)].set_index("rmax")
            x = xsum[(xsum.model == key) & (xsum.fd == fd)].set_index("rmax")
            if s.empty:
                continue
            rul = np.asarray(cm.load_rul(fd), float)
            # the calibration horizons of Section 7.3, the same for every architecture
            preds = [solve(rul, r, cell(s, r)) for r in CALIB if r in s.index]
            lo, hi = math.floor(np.nanmin(preds)), math.ceil(np.nanmax(preds))
            mid = LSTM_DERIVED[fd] if key == "lstm" else math.floor((lo + hi) / 2 + 0.5)
            at = lambda r: cell(s, r) if r in s.index else cell(x, r)
            sd = lambda r: (float(s.loc[r, "std"]) if r in s.index else
                            float(x.loc[r, "std"]) if r in x.index else float("nan"))
            opt = s["mean"].idxmin()
            # the spread between seeds in the four cells the row compares, pooled
            row_sd = float(np.sqrt(np.nanmean([sd(r) ** 2 for r in
                                               (125.0, ASIF[fd], float(mid), opt)])))
            # the single calibration Section 7.3 uses to rule out circularity: one run at 90
            p90 = solve(rul, 90.0, cell(s, 90.0)) if 90.0 in s.index else float("nan")
            row = dict(key=key, arch=lab, fd=fd, conv=at(125.0), asif_h=ASIF[fd], asif=at(ASIF[fd]),
                       asif_floor=floor(rul, ASIF[fd]), d_lo=lo, d_hi=hi, d_h=mid,
                       derived=at(float(mid)), opt_h=opt, opt=s["mean"].min(),
                       r250=cell(s, 250.0), row_sd=row_sd, p90=p90)
            rows.append(row)
            print("  %-4s %s  125: %6.2f | detected %3.0f: %6.2f (floor %5.2f) | (20) %d-%d"
                  " -> %d: %6.2f (from 90 alone: %.1f) | best swept %3.0f: %6.2f"
                  % (lab, fd, row["conv"], ASIF[fd], row["asif"], row["asif_floor"], lo, hi,
                     mid, row["derived"], p90, opt, row["opt"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "v29_horizons.csv"), index=False)

    print("\n   plan for the v26 runs at the horizon of (20):")
    print("   " + ",".join("%s:%s:%d" % (r.key, r.fd, r.d_h) for r in t.itertuples()
                         if r.arch != "LSTM" and np.isnan(r.derived)))

    print("\n5. Spread over horizons within an architecture, and over architectures")
    for fd in FDS:
        u = t[t.fd == fd]
        if u.empty:
            continue
        print("  %s  RMSE(250)/best: %s | at 125 across architectures %.2f-%.2f (x%.2f)"
              " | best across architectures %.2f-%.2f"
              % (fd, ", ".join("%s %.2f" % (a, r) for a, r in zip(u.arch, u.r250 / u.opt)),
                 u.conv.min(), u.conv.max(), u.conv.max() / u.conv.min(), u.opt.min(),
                 u.opt.max()))

    print("\n5b. Seed spread, and the horizons the sweep cannot separate from the best")
    for key, lab in ARCHS:
        for fd in FDS:
            s = summ[(summ.model == key) & (summ.fd == fd)].set_index("rmax")
            if s.empty:
                continue
            pooled = float(np.sqrt((s["std"] ** 2).mean()))
            near = [r for r in s.index if s.loc[r, "mean"] <= s["mean"].min() + 2 * pooled]
            lo_h = min(s.index)
            print("  %-4s %s  pooled seed sd %.2f, max %.2f | within 2 pooled sd of the best:"
                  " %s | shortest swept %g is %+.0f%%, 250 is %+.0f%% from the best"
                  % (lab, fd, pooled, s["std"].max(), [int(r) for r in near], lo_h,
                     100 * (s.loc[lo_h, "mean"] / s["mean"].min() - 1),
                     100 * (cell(s, 250.0) / s["mean"].min() - 1)))
    t["pooled_sd"] = [float(np.sqrt((summ[(summ.model == r.key) & (summ.fd == r.fd)]
                                     ["std"] ** 2).mean())) for r in t.itertuples()]
    t.to_csv(os.path.join(RES, "v29_horizons.csv"), index=False)

    # from the errors to the two decimals Table 8 prints, so that a reader can recompute each
    # percentage from the table
    print("\n5c. The horizon of (20) against the convention and the best swept horizon "
          "(errors as Table 8 prints them)")
    for r in t.itertuples():
        if np.isnan(r.derived):
            continue
        d, c, o = round(r.derived, 2), round(r.conv, 2), round(r.opt, 2)
        print("  %-4s %s  (20) %d: %.2f | vs 125: %+.1f%% | vs best swept: %+.1f%%"
              % (r.arch, r.fd, r.d_h, d, 100 * (d / c - 1), 100 * (d / o - 1)))

    print("\n6. LaTeX rows of Table 8 (tab:thresholds)")
    for key, lab in ARCHS:
        u = t[t.arch == lab]
        for i, r in enumerate(u.itertuples()):
            vals = [r.conv, r.asif, r.derived, r.opt]
            best = np.nanmin(vals)
            # bold where the printed value equals the lowest printed value of the row
            f = lambda v: "--" if np.isnan(v) else (
                "$\\mathbf{%.2f}$" % v if "%.2f" % v == "%.2f" % best else "$%.2f$" % v)
            # every cell wrapped in \rev{}, the table being new in this revision
            cells = [lab if i == 0 else "", r.fd, f(r.conv),
                     "%s ($%d$)" % (f(r.asif), r.asif_h), "%s ($%d$)" % (f(r.derived), r.d_h),
                     "%s ($%d$)" % (f(r.opt), r.opt_h), "$%.2f$" % r.row_sd]
            print(" & ".join("\\rev{%s}" % c if c else "" for c in cells) + " \\\\")
        if key != ARCHS[-1][0]:
            print("\\midrule")


if __name__ == "__main__":
    main()
