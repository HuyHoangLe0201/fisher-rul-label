"""
V30 -- how the horizon of equation (20) depends on the distribution of remaining life
(round 2; Sections 6.3, 7.3 and 7.4).

Section 7.3 solves eps^2 Rmax = E[(R - Rmax)_+] with R distributed as the remaining life of
the C-MAPSS test engines, taken from the held-out official RUL, and with eps read from errors
measured on the test engines. No engine's label enters individually, but the test population
does. This script asks what the condition returns without the held-out RUL: the distribution
is estimated from the training engines' lifetimes, conditioned on the number of cycles each
test engine has already been observed for (an input, not a label): R_i ~ {T_j - t_i : T_j >
t_i}, each test engine weighted equally. eps is calibrated exactly as in Section 7.3, so the
comparison isolates the distribution.

Reports, for each architecture and subset: the range the condition returns over the
calibration horizons 90, 110, 125, 145 and 175 under each distribution, the mean excess of
remaining life over 125 cycles under each, and the swept error at the midpoint of the
label-free range (interpolated linearly on the sweep; blank beyond the last horizon swept)
relative to the best swept error.

usage: python v30_horizon_labelfree.py      (reads results/v29_summary.csv)
"""
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import cmapss as cm
import fisher_lab as fl

CAL = (90.0, 110.0, 125.0, 145.0, 175.0)
FDS = ("FD001", "FD003", "FD002", "FD004")


def labelfree(fd):
    life = cm.load_raw(fd, "train").groupby("unit").cycle.max().to_numpy(float)
    seen = cm.load_raw(fd, "test").groupby("unit").cycle.max().to_numpy(float)
    out = []
    for t in seen:
        r = life[life > t] - t
        if len(r) == 0:
            r = np.array([1.0])
        out.append(np.repeat(r, 4000 // len(r) + 1)[:4000])
    return np.concatenate(out)


def solve(rul_eval, dist, rmax, rmse):
    f0 = math.sqrt(np.mean((rul_eval - np.minimum(rul_eval, rmax)) ** 2))
    eps = math.sqrt(max(rmse ** 2 - f0 ** 2, 0.0)) / rmax
    return brentq(lambda x: eps ** 2 * x - float(np.mean(np.maximum(dist - x, 0.0))),
                  1.0, 2000.0)


def main():
    summ = pd.read_csv(os.path.join(fl.RESULT_DIR, "v29_summary.csv"))
    rows = []
    for fd in FDS:
        test = np.asarray(cm.load_rul(fd), float)
        lf = labelfree(fd)
        print("%s  mean excess over 125: held-out %.2f, label-free %.2f | mean RUL %.0f vs %.0f"
              % (fd, np.maximum(test - 125, 0).mean(), np.maximum(lf - 125, 0).mean(),
                 test.mean(), lf.mean()))
        for model, lab in (("lstm", "LSTM"), ("dcnn", "DCNN"), ("dastc", "DAST"),
                           ("dmix", "Dual-Mixer")):
            s = summ[(summ.model == model) & (summ.fd == fd)].set_index("rmax")["mean"]
            a = [solve(test, test, r, s[r]) for r in CAL if r in s.index]
            b = [solve(test, lf, r, s[r]) for r in CAL if r in s.index]
            mid = (min(b) + max(b)) / 2
            err = (float(np.interp(mid, s.index, s.values)) if mid <= s.index.max()
                   else float("nan"))
            rows.append(dict(fd=fd, arch=lab, held_lo=min(a), held_hi=max(a), free_lo=min(b),
                             free_hi=max(b), free_mid=mid, err_at_mid=err, best=s.min()))
            print("   %-4s held-out %3.0f-%3.0f | label-free %3.0f-%3.0f, error there %s"
                  % (lab, min(a), max(a), min(b), max(b),
                     "beyond the sweep" if np.isnan(err) else
                     "%.2f (%+.0f%% on the best swept %.2f)" % (err, 100 * (err / s.min() - 1),
                                                                 s.min())))
    pd.DataFrame(rows).to_csv(os.path.join(fl.RESULT_DIR, "v30_horizon_labelfree.csv"),
                              index=False)


if __name__ == "__main__":
    main()
