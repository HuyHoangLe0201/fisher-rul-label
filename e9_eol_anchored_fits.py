# -*- coding: utf-8 -*-
"""E9  degradation-model fits on the EoL-anchored battery signal.

E8 fitted the five candidate families to the state-of-health record returned by
fl.load_battery_capacity, which clips at SoH = 0 and keeps cycling past end of life; 27 to
64 per cent of each record is therefore a constant zero floor.  That is the scale Section 7.6
documents as protocol defect (i), and Section 7.1 states that the evaluation window used in
this paper is truncated at the first crossing of C_eol instead.

This script repeats the E8 fit on the EoL-anchored signal produced by
protocol_v2.eol_anchored_soh, so that the degradation parameters describe the same target the
models are trained on.  It reports both fits side by side, because the difference between
them measures how far a saturated tail moves a physics fit.

Reuses E8's fit_family, MODELS and YFUNC unchanged, so the two sets of numbers are produced
by one protocol and differ only in the signal.

    python e9_eol_anchored_fits.py
"""
import os
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e8_model_selection as e8      # noqa: E402  (module has a __main__ guard)
import fisher_lab as fl              # noqa: E402
import protocol_v2 as p2             # noqa: E402

mp.mp.dps = 25
CELLS = ["B0005", "B0006", "B0007", "B0018"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                   "e9_eol_anchored_fits.csv")


def r2_of(y, pred):
    sse = float(np.sum((y - pred) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2)) + 1e-300
    return 1.0 - sse / tss, sse


def cv_sqrt_I(dydt):
    """CV of |dy*/dtau| over tau ~ U[0,1]; equals CV of sqrt(I) under homoscedastic noise."""
    m1 = mp.quad(dydt, [0, 1])
    m2 = mp.quad(lambda t: dydt(t) ** 2, [0, 1])
    return float(mp.sqrt(m2 - m1 ** 2) / m1)


def d_stretched(ab, b):
    return lambda t: ab * b * t ** (b - 1) * mp.e ** (-ab * t ** b)


def d_logistic(k, t0):
    return lambda t: k * mp.e ** (k * (t - t0)) / (1 + mp.e ** (k * (t - t0))) ** 2


def gap(ab, b):
    """Misspecification gap Delta = int_0^1 (y* - (1-tau))^2 dtau, as drawn in Figure 1."""
    y = lambda t: (mp.e ** (-ab * t ** b) - mp.e ** -ab) / (1 - mp.e ** -ab)
    return float(mp.quad(lambda t: (y(t) - (1 - t)) ** 2, [0, 1]))


def fit_all(sig):
    tau = np.linspace(0.0, 1.0, len(sig))
    out = {}
    for m in e8.MODEL_ORDER:
        par, sse, pred, at_bound = e8.fit_family(m, tau, sig)
        r2, _ = r2_of(sig, pred)
        npar = e8.MODELS[m]["npar"]
        aic = len(sig) * np.log(max(sse, 1e-300) / len(sig)) + 2 * (npar + 1)
        out[m] = dict(par=par, sse=sse, r2=r2, aic=float(aic), at_bound=at_bound)
    order = sorted(e8.MODEL_ORDER, key=lambda m: out[m]["aic"])
    for i, m in enumerate(order):
        out[m]["rank"] = i + 1
    return out


rows = []
print("=" * 92)
print("E9  the same five families, fitted to the EoL-anchored signal")
print("=" * 92)
for c in CELLS:
    full = np.asarray(fl.load_battery_capacity(c)[0], float)
    soh = np.asarray(p2.eol_anchored_soh(c), float)
    floor = float(np.flatnonzero(full <= 0.0)[0]) / (len(full) - 1)
    print(f"\n  {c}  full record n={len(full)}, floor at tau={floor:.3f};  "
          f"EoL-anchored n={len(soh)}")
    fF, fT = fit_all(full), fit_all(soh)
    for tag, f in (("clipped record (E8, Table 9 as printed)", fF),
                   ("EoL-anchored  (this script)", fT)):
        s = f["stretched"]
        ab, b = s["par"]["ab"], s["par"]["b"]
        print(f"    {tag:<42} ab={ab:8.3f}  b={b:6.3f}  R2={s['r2']:.4f}  "
              f"rank={s['rank']}/5{'  AT BOUND' if s['at_bound'] else ''}")
    s, l = fT["stretched"], fT["logistic"]
    ab, b = s["par"]["ab"], s["par"]["b"]
    k, t0 = l["par"]["k"], l["par"]["t0"]
    cs, cl = cv_sqrt_I(d_stretched(ab, b)), cv_sqrt_I(d_logistic(k, t0))
    print(f"    CV_sqrt(I) on the EoL-anchored fit: stretched {cs:.3f}  logistic {cl:.3f}"
          f"   cost ratio {1 + cs ** 2:.3f} / {1 + cl ** 2:.3f}")
    rows.append(dict(cell=c, n_full=len(full), n_eol=len(soh), floor_tau=floor,
                     ab_clipped=fF["stretched"]["par"]["ab"],
                     b_clipped=fF["stretched"]["par"]["b"],
                     r2_clipped=fF["stretched"]["r2"],
                     ab_eol=ab, b_eol=b, r2_eol=s["r2"],
                     at_bound_eol=s["at_bound"], rank_eol=s["rank"],
                     k_eol=k, t0_eol=t0, r2_logistic_eol=l["r2"],
                     cv_stretched_eol=cs, cv_logistic_eol=cl,
                     ratio_stretched_eol=1 + cs ** 2, ratio_logistic_eol=1 + cl ** 2,
                     gap_eol=gap(ab, b)))

print("\n" + "=" * 92)
print("summary")
print("=" * 92)
b_c = [r["b_clipped"] for r in rows]
b_e = [r["b_eol"] for r in rows]
cv_e = [r["cv_stretched_eol"] for r in rows]
cv_l = [r["cv_logistic_eol"] for r in rows]
print(f"  clipped record : b {min(b_c):.2f}--{max(b_c):.2f}")
print(f"  EoL-anchored   : b {min(b_e):.2f}--{max(b_e):.2f}   "
      f"CV_S {min(cv_e):.2f}--{max(cv_e):.2f}   "
      f"ratio {1 + min(cv_e) ** 2:.2f}--{1 + max(cv_e) ** 2:.2f}")
print(f"  logistic on the same signal: CV_S {min(cv_l):.2f}--{max(cv_l):.2f}   "
      f"ratio {1 + min(cv_l) ** 2:.2f}--{1 + max(cv_l) ** 2:.2f}")
atb = [r["cell"] for r in rows if r["at_bound_eol"] or r["ab_eol"] <= 2e-3]
print(f"  alpha_b at its lower bound on: {atb or 'none'}")
print("     as alpha_b -> 0 the family tends to 1 - tau^b, the power law, so these cells")
print("     are described by a power law of exponent b rather than by a knee")
print(f"  every EoL-anchored b exceeds unity: {all(x > 1 for x in b_e)}")
print(f"  every EoL-anchored cell substantial (CV_S > 0.5): {all(x > 0.5 for x in cv_e)}")
print(f"  gaps for Figure 1(c): "
      + ", ".join(f"{r['cell']} {r['gap_eol']:.4f}" for r in rows))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
import csv  # noqa: E402
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"\n  written {OUT}")
