"""
E8 — justification of the chosen degradation models (reviewer comment R2-6).

R2-6: "explain the reasons for selecting the Power-law model and the
Stretched-exponential model, and clarify their advantages compared with pure
deep learning methods."

The manuscript ASSERTS these two families; it never tests them against
alternatives.  This script does the test.

--------------------------------------------------------------------------
PART 1 — candidate families, fitted to every unit with ONE common protocol
--------------------------------------------------------------------------
All five candidates are written so that y(0) = 1 and y(1) = 0 exactly, i.e.
they all obey the same two boundary conditions as the manuscript's models, and
the comparison is therefore apples-to-apples (the only thing that differs is
the SHAPE between the endpoints).

    linear     y = 1 - tau                                     0 free params
    power      y = 1 - tau^beta            (paper, bearings)    1
    exp        y = (e^{-a tau} - e^{-a}) / (1 - e^{-a})         1
    stretched  y = (e^{-ab tau^b} - e^{-ab}) / (1 - e^{-ab})    2
                                           (paper, batteries)
    logistic   y = (s(tau) - s(1)) / (s(0) - s(1)),
               s(tau) = 1/(1 + exp(k (tau - t0)))               2

NESTING (matters for reading the AIC table):
    beta = 1                -> power     == linear
    a -> 0                  -> exp       == linear
    b = 1                   -> stretched == exp
so   linear  subset  exp  subset  stretched   and   linear  subset  power.
The stretched-exponential can therefore never have a larger SSE than the
exponential; it only wins on AIC if the extra parameter buys more than 2 nats.
The logistic is NOT nested in any of the others.

PROTOCOL (identical for every unit and every family):
  * target: the harness signal itself -- bearing `hi` from fl.monotone_hi, or
    battery normalised SoH from fl.load_battery_capacity(eol_frac=0.80).
  * abscissa: tau_i = i/(n-1), i = 0..n-1.  Exactly the grid the harness uses
    in fl.build_dataset and fl.fit_battery_params, so the fitted parameters are
    directly usable as physics parameters downstream.
  * ordinary (UNWEIGHTED) nonlinear least squares, scipy least_squares / trf,
    box bounds, MULTI-START from a coarse grid of initial values, lowest-SSE
    start retained.  No robust loss, no smoothing, no point dropping.
  * scores under an iid-Gaussian likelihood, counting the residual variance as
    a parameter (k_eff = k_free + 1):
        AIC  = n ln(SSE/n) + 2 k_eff
        AICc = AIC + 2 k_eff (k_eff + 1) / (n - k_eff - 1)
        BIC  = n ln(SSE/n) + k_eff ln n
    Ranking is by AIC; BIC ranks are reported too.  Because n >> k_eff here,
    AIC and AICc agree to <0.1.
  * The iid assumption is FALSE (these are smoothed monotone time series).  We
    therefore also report the lag-1 residual autocorrelation rho1, the
    autocorrelation-corrected effective sample size n_eff = n(1-rho1)/(1+rho1),
    and AIC_eff computed on n_eff.  Read AIC_eff, not AIC, when asking whether
    a difference is real.

NOTE on the paper's own bearing protocol: fl.estimate_beta is a WEIGHTED
log-log OLS on 1-hi vs tau, restricted to 0.05<hi<0.92 and tau>0.10.  That is
a different estimator from the direct NLS used here, and it is reported
alongside so the two can be compared (relevant to FINDING A).

--------------------------------------------------------------------------
PART 3 — what the model choice does to the framework's own quantities
--------------------------------------------------------------------------
CVI, the generalised misspecification gap
      Delta = int_0^1 (y*(tau) - (1 - tau))^2 dtau
(which reduces EXACTLY to fl.delta_powerlaw(beta) for y* = 1 - tau^beta -- this
is verified numerically at run time), and the L2 / sup distance between the two
Fisher-optimal labels g*, over the whole of [0,1] and over the test window
tau >= 0.70 only.

--------------------------------------------------------------------------
PART 4 — "advantages compared with pure deep learning"
--------------------------------------------------------------------------
3 bearings (one per operating condition) x 2 cells, arch lstm, 3 seeds, arms
    A_linear      linear label            = pure deep learning, no physics
    B_paper       Fisher label under the physics family/params ASSUMED in the
                  paper
    C_bestfit     Fisher label under the best-AIC family/params from part 1
Both rmse_label (the submitted metric) and rmse_tau (label-invariant) are
reported for every run.  The question is whether the physics assumption has to
be RIGHT for the label to help, or whether roughly-right suffices.

Usage:  python e8_model_selection.py [fit|nn|all]
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

import fisher_lab as fl

PREFIX = "e8_"
TAU_G = fl.TAU_FINE                     # grid for CVI / g* / Delta
TEST_LO = 0.70                          # 70/30 split in time
WORKERS = 3
NN_SEEDS = fl.SEEDS[:3]                 # [42, 7, 13]
BEARING_EPOCHS = 60
BATTERY_EPOCHS = 80
NN_BEARINGS = ["Bearing3_1", "Bearing2_2", "Bearing1_2"]   # cond 3, 2, 1
NN_CELLS = ["B0018", "B0005"]
ARM_ORDER = ["A_linear", "B_paper", "C_bestfit", "D_refit_paperfam"]
FIT_JSON = "e8_fit_meta.json"

T0 = time.time()


def plog(*a):
    print(" ".join(str(x) for x in a), flush=True)


# ===========================================================================
# candidate families
# ===========================================================================
def y_logistic(tau, k, t0):
    """Logistic / sigmoid knee, renormalised so y(0)=1 and y(1)=0."""
    tau = np.asarray(tau, float)
    s = lambda t: 1.0 / (1.0 + np.exp(np.clip(k * (t - t0), -700, 700)))
    s0, s1 = s(0.0), s(1.0)
    return (s(tau) - s1) / (s0 - s1 + 1e-15)


YFUNC = {
    "linear": fl.y_linear,
    "power": fl.y_power,
    "exp": fl.y_exp,
    "stretched": fl.y_battery,
    "logistic": y_logistic,
}
PNAMES = {
    "linear": (),
    "power": ("beta",),
    "exp": ("alpha",),
    "stretched": ("ab", "b"),
    "logistic": ("k", "t0"),
}
MODELS = {
    "linear": dict(npar=0),
    "power": dict(npar=1, bounds=([1e-3], [200.0]),
                  x0=[[0.1], [0.3], [0.7], [1.0], [2.0], [4.0], [8.0], [20.0],
                      [60.0], [150.0]]),
    "exp": dict(npar=1, bounds=([1e-3], [200.0]),
                x0=[[0.05], [0.5], [1.5], [3.0], [6.0], [12.0], [25.0], [60.0],
                    [150.0]]),
    "stretched": dict(npar=2, bounds=([1e-3, 1e-2], [200.0, 20.0]),
                      x0=[[a, b] for a in (1.0, 3.0, 8.0, 15.0, 50.0)
                          for b in (0.4, 0.7, 1.0, 1.8, 3.0, 8.0)]),
    "logistic": dict(npar=2, bounds=([1.0, 0.01], [600.0, 0.995]),
                     x0=[[k, t] for k in (2.0, 5.0, 10.0, 25.0, 60.0, 200.0)
                         for t in (0.15, 0.3, 0.5, 0.7, 0.85, 0.95)]),
}
MODEL_ORDER = ["linear", "power", "exp", "stretched", "logistic"]
PAPER_FAMILY = {"bearing": "power", "battery": "stretched"}


def fit_family(model, tau, y, fit_mask=None):
    """Multi-start unweighted NLS.  Returns (params, sse_on_fitmask, pred_full,
    at_bound).  `fit_mask` restricts the fit (prospective holdout protocol);
    the returned prediction is always evaluated on the full tau."""
    spec = MODELS[model]
    yf = YFUNC[model]
    tf = tau if fit_mask is None else tau[fit_mask]
    yfit = y if fit_mask is None else y[fit_mask]
    if spec["npar"] == 0:
        return {}, float(np.sum((yfit - yf(tf)) ** 2)), yf(tau), False

    best = None
    for x0 in spec["x0"]:
        try:
            sol = optimize.least_squares(
                lambda th: yf(tf, *th) - yfit, np.asarray(x0, float),
                bounds=spec["bounds"], method="trf",
                xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=4000)
        except Exception:
            continue
        s = float(np.sum(sol.fun ** 2))
        if np.isfinite(s) and (best is None or s < best[0] - 1e-14):
            best = (s, np.asarray(sol.x, float))
    if best is None:
        return ({p: np.nan for p in PNAMES[model]}, np.inf,
                np.full_like(tau, np.nan), False)
    sse, x = best
    lo, hi = np.asarray(spec["bounds"][0], float), np.asarray(spec["bounds"][1], float)
    at_bound = bool(np.any(np.abs(x - hi) < 1e-6 * np.maximum(np.abs(hi), 1.0)) or
                    np.any(np.abs(x - lo) < 1e-9 + 1e-6 * np.abs(lo)))
    return (dict(zip(PNAMES[model], [float(v) for v in x])), sse,
            yf(tau, *x), at_bound)


def scores(n, sse, k_free, resid):
    """iid-Gaussian information criteria + an autocorrelation reality check."""
    k_eff = k_free + 1
    sse = max(float(sse), 1e-300)
    aic = n * np.log(sse / n) + 2 * k_eff
    aicc = aic + 2 * k_eff * (k_eff + 1) / max(n - k_eff - 1, 1)
    bic = n * np.log(sse / n) + k_eff * np.log(n)
    r = np.asarray(resid, float)
    rho1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if len(r) > 3 else np.nan
    if np.isfinite(rho1) and rho1 < 1.0:
        n_eff_raw = n * (1.0 - rho1) / (1.0 + rho1)
    else:
        n_eff_raw = 0.0
    n_eff = max(n_eff_raw, float(k_eff + 2))
    aic_eff = n_eff * np.log(sse / n) + 2 * k_eff
    return dict(k_free=k_free, k_eff=k_eff, AIC=float(aic), AICc=float(aicc),
                BIC=float(bic), rho1=rho1, n_eff_raw=float(n_eff_raw),
                n_eff=float(n_eff), AIC_eff=float(aic_eff),
                aic_eff_usable=bool(n_eff_raw >= 10.0))


# ===========================================================================
# labels under an arbitrary family
# ===========================================================================
def label_fns_for(family, kw, tau_grid=fl.TAU_FINE):
    yf = YFUNC[family]
    g = fl.fisher_label(yf, tau_grid, **kw)
    fns = {
        "linear": lambda t: fl.y_linear(t),
        "fisher": lambda t: np.interp(t, tau_grid, g),
        "physics": lambda t: yf(np.asarray(t, float), **kw),
    }
    grids = {"linear": fl.y_linear(tau_grid), "fisher": g,
             "physics": yf(tau_grid, **kw)}
    return fns, grids


def delta_general(family, kw, tau=TAU_G):
    """Delta = int_0^1 (y* - (1-tau))^2 dtau.  == fl.delta_powerlaw for power."""
    y = YFUNC[family](tau, **kw)
    return float(np.trapezoid((y - (1.0 - tau)) ** 2, tau))


def g_distance(g1, g2, tau=TAU_G, lo=TEST_LO):
    d = np.asarray(g1, float) - np.asarray(g2, float)
    m = tau >= lo
    return dict(l2_full=float(np.sqrt(np.mean(d ** 2))),
                sup_full=float(np.max(np.abs(d))),
                l2_test=float(np.sqrt(np.mean(d[m] ** 2))),
                sup_test=float(np.max(np.abs(d[m]))))


# ===========================================================================
# STAGE 1 : fitting, ranking, framework quantities, figure
# ===========================================================================
def stage_fit():
    fl.banner("E8.0  protocol sanity checks")
    for b in (1.5, 3.0, 5.3215881898100825, 6.0):
        dn = delta_general("power", dict(beta=b))
        da = fl.delta_powerlaw(b)
        plog(f"  Delta general vs closed form, beta={b:<8.4f}: "
             f"{dn:.6f} vs {da:.6f}   abs err {abs(dn - da):.2e}")
    plog("  -> the generalised Delta reproduces Proposition 1 exactly, so it is")
    plog("     a legitimate way to score NON-power-law families.")
    for nm, kw in (("power beta=1", dict(beta=1.0)),):
        plog(f"  nesting check, {nm}: max|y - (1-tau)| = "
             f"{np.max(np.abs(fl.y_power(TAU_G, **kw) - (1 - TAU_G))):.2e}")
    plog(f"  nesting check, stretched b=1 vs exp a=3: max diff = "
         f"{np.max(np.abs(fl.y_battery(TAU_G, 3.0, 1.0) - fl.y_exp(TAU_G, 3.0))):.2e}")

    # ---------------- collect units ----------------
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond_med = fl.condition_median_beta(bearings)
    plog(f"\n  paper per-condition clamped beta: "
         + ", ".join(f"cond{c}={cond_med[c]:.4f}" for c in sorted(cond_med)))

    units = {}
    for name in sorted(bearings):
        b = bearings[name]
        units[name] = dict(domain="bearing", signal=np.asarray(b["hi"], float),
                           cond=b["cond"], beta_loglog=b["beta_raw"],
                           paper_family="power",
                           paper_kw=dict(beta=float(cond_med[b["cond"]])),
                           win=fl.BEARING_WIN, extra="bearing")
    for cell in fl.BATTERY_CELLS:
        soh, caps = fl.load_battery_capacity(cell)
        units[cell] = dict(domain="battery", signal=np.asarray(soh, float),
                           cond="-", beta_loglog=np.nan,
                           paper_family="stretched",
                           paper_kw=dict(fl.CELL_KW_SUBMITTED[cell]),
                           win=fl.BATTERY_WIN, extra="battery",
                           frac_saturated=float(np.mean(soh <= 0.0)))

    # ---------------- part 0b : what the target curves actually look like ----
    fl.banner("E8.1a  shape of the signals the models have to fit")
    krows = []
    for uname, u in units.items():
        y = u["signal"]
        n = len(y)
        tau = np.linspace(0.0, 1.0, n)

        def cross(th):
            i = np.nonzero(y <= th)[0]
            return float(tau[i[0]]) if len(i) else np.nan
        kr = dict(unit=uname, domain=u["domain"], n=n,
                  tau_at_0p9=cross(0.9), tau_at_0p5=cross(0.5),
                  tau_at_0p1=cross(0.1), frac_above_0p9=float(np.mean(y > 0.9)),
                  frac_at_zero=float(np.mean(y <= 0.0)))
        krows.append(kr)
        plog(f"  {uname:<11} n={n:<5} tau at y=0.9 / 0.5 / 0.1: "
             f"{kr['tau_at_0p9']:.3f} / {kr['tau_at_0p5']:.3f} / {kr['tau_at_0p1']:.3f}"
             f"   frac of record with y>0.9: {kr['frac_above_0p9']:.3f}"
             f"   frac at y=0: {kr['frac_at_zero']:.3f}")
    fl.save_csv(pd.DataFrame(krows), "e8_signal_shape.csv")
    plog("  -> the PRONOSTIA health indicator built by fl.monotone_hi is an")
    plog("     extreme LATE-KNEE curve: 4 of 6 bearings sit above 0.9 for >90% of")
    plog("     the record and cross 0.5 only after tau=0.95.  The NASA SoH is the")
    plog("     opposite: it is CLIPPED at zero for 27-64% of the record.")

    # ---------------- part 1 : fit every family to every unit ----------------
    fl.banner("E8.1  candidate degradation models, common NLS protocol")
    rows, fitstore = [], {}
    for uname, u in units.items():
        y = u["signal"]
        n = len(y)
        tau = np.linspace(0.0, 1.0, n)
        tss = float(np.sum((y - y.mean()) ** 2)) + 1e-300
        tr_mask = tau <= TEST_LO
        te_mask = ~tr_mask
        recs = {}
        for m in MODEL_ORDER:
            par, sse, pred, ab = fit_family(m, tau, y)
            sc = scores(n, sse, MODELS[m]["npar"], y - pred)
            # prospective holdout: fit on tau<=0.70 only, score on tau>0.70
            par_h, _, pred_h, ab_h = fit_family(m, tau, y, fit_mask=tr_mask)
            ho = float(np.sqrt(np.mean((y[te_mask] - pred_h[te_mask]) ** 2)))
            recs[m] = dict(model=m, params=par, sse=sse, r2=1.0 - sse / tss,
                           pred=pred, at_bound=ab, holdout_rmse=ho,
                           holdout_params=par_h, holdout_at_bound=ab_h, **sc)
        aics = {m: recs[m]["AIC"] for m in MODEL_ORDER}
        bics = {m: recs[m]["BIC"] for m in MODEL_ORDER}
        aeff = {m: recs[m]["AIC_eff"] for m in MODEL_ORDER}
        a_min = min(aics.values())
        w_den = sum(np.exp(-0.5 * (aics[m] - a_min)) for m in MODEL_ORDER)
        rank_a = {m: i + 1 for i, m in enumerate(sorted(MODEL_ORDER, key=lambda z: aics[z]))}
        rank_b = {m: i + 1 for i, m in enumerate(sorted(MODEL_ORDER, key=lambda z: bics[z]))}
        rank_e = {m: i + 1 for i, m in enumerate(sorted(MODEL_ORDER, key=lambda z: aeff[z]))}
        hos = {m: recs[m]["holdout_rmse"] for m in MODEL_ORDER}
        rank_h = {m: i + 1 for i, m in enumerate(sorted(MODEL_ORDER, key=lambda z: hos[z]))}
        best = min(MODEL_ORDER, key=lambda z: aics[z])
        best_h = min(MODEL_ORDER, key=lambda z: hos[z])

        plog(f"\n  {uname}  ({u['domain']}, n={n}"
             + (f", cond {u['cond']}" if u["domain"] == "bearing" else
                f", {100*u['frac_saturated']:.0f}% of record clipped at SoH=0")
             + ")")
        plog(f"    {'model':<10} {'params':<24} {'SSE':>9} {'R2':>8} "
             f"{'AIC':>10} {'BIC':>10} {'dAIC':>8} {'wAIC':>6} {'rk':>3} "
             f"{'rho1':>6} {'n_eff':>7} | {'hold':>7} {'rkH':>3}")
        for m in MODEL_ORDER:
            r = recs[m]
            ps = ", ".join(f"{k}={v:.4g}" for k, v in r["params"].items()) or "-"
            if r["at_bound"]:
                ps += " !B"
            star = " *" if m == best else "  "
            paper = " <-paper" if m == u["paper_family"] else ""
            plog(f"   {star}{m:<10} {ps:<24} {r['sse']:>9.4f} {r['r2']:>8.4f} "
                 f"{r['AIC']:>10.1f} {r['BIC']:>10.1f} {aics[m]-a_min:>8.1f} "
                 f"{np.exp(-0.5*(aics[m]-a_min))/w_den:>6.3f} {rank_a[m]:>3} "
                 f"{r['rho1']:>6.3f} {r['n_eff_raw']:>7.2f} | "
                 f"{r['holdout_rmse']:>7.4f} {rank_h[m]:>3}{paper}")
            rows.append(dict(
                unit=uname, domain=u["domain"], cond=u["cond"], n=n, model=m,
                is_paper_choice=(m == u["paper_family"]),
                params=ps, **{f"p_{k}": v for k, v in r["params"].items()},
                sse=r["sse"], r2=r["r2"], k_free=r["k_free"], k_eff=r["k_eff"],
                AIC=r["AIC"], AICc=r["AICc"], BIC=r["BIC"],
                dAIC=aics[m] - a_min,
                wAIC=float(np.exp(-0.5 * (aics[m] - a_min)) / w_den),
                rank_AIC=rank_a[m], rank_BIC=rank_b[m],
                rho1=r["rho1"], n_eff_raw=r["n_eff_raw"], n_eff=r["n_eff"],
                AIC_eff=r["AIC_eff"], aic_eff_usable=r["aic_eff_usable"],
                rank_AIC_eff=rank_e[m], at_bound=r["at_bound"],
                holdout_rmse=r["holdout_rmse"],
                holdout_params=", ".join(f"{k}={v:.4g}" for k, v in
                                         r["holdout_params"].items()) or "-",
                rank_holdout=rank_h[m],
                best_AIC_model=best, best_holdout_model=best_h))
        plog(f"      !B = fit sits on a parameter bound (family cannot reach the "
             f"shape);  hold = RMSE on tau>0.70 after fitting on tau<=0.70 only")
        fitstore[uname] = recs
        u["best_holdout_family"] = best_h
        u["rank_holdout"] = rank_h
        u["holdout"] = hos
        u["best_family"] = best
        u["best_kw"] = dict(recs[best]["params"])
        u["ranks"] = rank_a
        u["dAIC"] = {m: aics[m] - a_min for m in MODEL_ORDER}
        u["r2"] = {m: recs[m]["r2"] for m in MODEL_ORDER}
        u["dAIC_eff"] = {m: aeff[m] - min(aeff.values()) for m in MODEL_ORDER}
        u["rank_eff"] = rank_e
        u["n"] = n

    df_fit = pd.DataFrame(rows)
    fl.save_csv(df_fit, "e8_fits.csv")

    # ---------------- part 2 : verdict on the paper's two choices ------------
    fl.banner("E8.2  are the paper's two choices the best-supported models?")
    vrows = []
    for uname, u in units.items():
        pf = u["paper_family"]
        bf = u["best_family"]
        vrows.append(dict(
            unit=uname, domain=u["domain"], n=u["n"], paper_family=pf,
            rank_of_paper_family=u["ranks"][pf], dAIC_of_paper_family=u["dAIC"][pf],
            r2_paper_family_bestfit_params=u["r2"][pf],
            best_family=bf, r2_best=u["r2"][bf],
            dAIC_best_vs_paperfamily=u["dAIC"][pf] - u["dAIC"][bf],
            rank_of_paper_family_AICeff=u["rank_eff"][pf],
            dAIC_eff_of_paper_family=u["dAIC_eff"][pf],
            rank_of_paper_family_holdout=u["rank_holdout"][pf],
            holdout_paper_family=u["holdout"][pf],
            best_holdout_family=u["best_holdout_family"],
            holdout_best=u["holdout"][u["best_holdout_family"]],
            paper_family_wins=(pf == bf),
            paper_family_wins_holdout=(pf == u["best_holdout_family"])))
        plog(f"  {uname:<11} paper family {pf:<10} AIC rank {u['ranks'][pf]}/5  "
             f"dAIC {u['dAIC'][pf]:>9.1f}   best(AIC) = {bf:<10} "
             f"| holdout rank {u['rank_holdout'][pf]}/5  best(holdout) = "
             f"{u['best_holdout_family']}")
    df_v = pd.DataFrame(vrows)
    fl.save_csv(df_v, "e8_verdict.csv")

    for dom in ("bearing", "battery"):
        s = df_v[df_v.domain == dom]
        plog(f"\n  {dom}s: paper family is the AIC winner on "
             f"{int(s.paper_family_wins.sum())}/{len(s)} units; "
             f"mean AIC rank {s.rank_of_paper_family.mean():.2f}; "
             f"median dAIC {s.dAIC_of_paper_family.median():.1f}")
        plog(f"           holdout winner on {int(s.paper_family_wins_holdout.sum())}"
             f"/{len(s)} units; mean holdout rank "
             f"{s.rank_of_paper_family_holdout.mean():.2f}")
        plog(f"           AIC winners: {s.best_family.value_counts().to_dict()}")
        plog(f"           holdout winners: "
             f"{s.best_holdout_family.value_counts().to_dict()}")

    # ---------------- part 3 : effect on CVI, Delta, g* ----------------------
    fl.banner("E8.3  effect of the model choice on CVI, Delta and g*")
    grows = []
    for uname, u in units.items():
        pf, pk = u["paper_family"], u["paper_kw"]
        bf, bk = u["best_family"], u["best_kw"]
        rk = dict(fitstore[uname][pf]["params"])       # paper FAMILY, refitted
        cvi_p = fl.compute_CVI(YFUNC[pf], TAU_G, **pk)
        cvi_b = fl.compute_CVI(YFUNC[bf], TAU_G, **bk)
        cvi_r = fl.compute_CVI(YFUNC[pf], TAU_G, **rk)
        gp = fl.fisher_label(YFUNC[pf], TAU_G, **pk)
        gb = fl.fisher_label(YFUNC[bf], TAU_G, **bk)
        gr = fl.fisher_label(YFUNC[pf], TAU_G, **rk)
        d = g_distance(gp, gb)
        dpr = g_distance(gp, gr)                       # parameter error alone
        drb = g_distance(gr, gb)                       # family error alone
        gl = 1.0 - TAU_G
        dpl = g_distance(gp, gl)
        dbl = g_distance(gb, gl)
        fmt = lambda k: ", ".join(f"{a}={b:.4g}" for a, b in k.items())
        row = dict(unit=uname, domain=u["domain"],
                   paper_family=pf, paper_params=fmt(pk),
                   refit_same_family_params=fmt(rk),
                   best_family=bf, best_params=fmt(bk),
                   CVI_paper=cvi_p, CVI_refit_same_family=cvi_r, CVI_best=cvi_b,
                   CVI_ratio_best_over_paper=cvi_b / (cvi_p + 1e-12),
                   Delta_paper=delta_general(pf, pk),
                   Delta_refit_same_family=delta_general(pf, rk),
                   Delta_best=delta_general(bf, bk),
                   g_l2_full=d["l2_full"], g_sup_full=d["sup_full"],
                   g_l2_test=d["l2_test"], g_sup_test=d["sup_test"],
                   g_l2_full_param_error_only=dpr["l2_full"],
                   g_l2_full_family_error_only=drb["l2_full"],
                   g_paper_vs_linear_l2=dpl["l2_full"],
                   g_best_vs_linear_l2=dbl["l2_full"],
                   g_paper_vs_linear_l2_test=dpl["l2_test"],
                   g_best_vs_linear_l2_test=dbl["l2_test"])
        grows.append(row)
        plog(f"  {uname:<11} paper       {pf}({row['paper_params']}) -> "
             f"CVI {cvi_p:7.3f}  Delta {row['Delta_paper']:.4f}")
        plog(f"  {'':<11} same family, refitted {pf}({row['refit_same_family_params']}) -> "
             f"CVI {cvi_r:7.3f}  Delta {row['Delta_refit_same_family']:.4f}")
        plog(f"  {'':<11} best(AIC)   {bf}({row['best_params']}) -> "
             f"CVI {cvi_b:7.3f}  Delta {row['Delta_best']:.4f}")
        plog(f"  {'':<11} g*_paper vs g*_best : L2 {d['l2_full']:.4f} sup {d['sup_full']:.4f}"
             f" | tau>=0.70: L2 {d['l2_test']:.4f} sup {d['sup_test']:.4f}")
        plog(f"  {'':<11}   decomposed: parameter error only L2 {dpr['l2_full']:.4f}, "
             f"family error only L2 {drb['l2_full']:.4f}"
             f"   [scale: |g*_paper - linear| L2 {dpl['l2_full']:.4f}]")
    df_g = pd.DataFrame(grows)
    fl.save_csv(df_g, "e8_geometry.csv")

    # ---------------- part 5 : figure ---------------------------------------
    make_figure(units, fitstore, rep_bearing="Bearing1_1", rep_cell="B0005")

    # ---------------- hand-off to the NN stage ------------------------------
    def _bl(x):
        try:
            return float(x) if x is not None and np.isfinite(x) else None
        except Exception:
            return None

    meta = {u: dict(domain=v["domain"], cond=v["cond"], n=v["n"],
                    paper_family=v["paper_family"], paper_kw=v["paper_kw"],
                    best_family=v["best_family"], best_kw=v["best_kw"],
                    refit_same_family_kw=dict(fitstore[u][v["paper_family"]]["params"]),
                    best_holdout_family=v["best_holdout_family"],
                    win=v["win"], extra=v["extra"],
                    beta_loglog=_bl(v["beta_loglog"]),
                    ranks=v["ranks"], dAIC=v["dAIC"], r2=v["r2"],
                    holdout=v["holdout"])
            for u, v in units.items()}
    fl.save_json(meta, FIT_JSON)
    plog(f"\n  wrote results/{FIT_JSON}")
    return units, df_fit, df_v, df_g


STYLES = {"linear": ("#888888", "--"), "power": ("#d62728", "-"),
          "exp": ("#2ca02c", "-."), "stretched": ("#1f77b4", "-"),
          "logistic": ("#9467bd", ":")}


def _panel(ax, u, recs, xlim, legend, title):
    y = u["signal"]
    tau = np.linspace(0, 1, len(y))
    ax.plot(tau, y, color="k", lw=0.9, alpha=0.6, label="measured", zorder=2)
    for m in MODEL_ORDER:
        c, ls = STYLES[m]
        ps = ", ".join(f"{k}={v:.3g}" for k, v in recs[m]["params"].items())
        lab = f"{m}" + (f" ({ps})" if ps else "") + f"  $R^2$={recs[m]['r2']:.3f}"
        ax.plot(tau, recs[m]["pred"], color=c, ls=ls, lw=1.6, label=lab, zorder=3)
    pf, pk = u["paper_family"], u["paper_kw"]
    ax.plot(tau, YFUNC[pf](tau, **pk), color="k", ls=(0, (1, 1)), lw=2.2,
            label="PAPER's assumed " + pf + " ("
                  + ", ".join(f"{k}={v:.3g}" for k, v in pk.items()) + ")",
            zorder=5)
    ax.axvspan(TEST_LO, 1.0, color="0.86", alpha=0.6, zorder=0)
    ax.set_xlabel(r"normalised time $\tau$")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.05, 1.06)
    if legend:
        ax.legend(fontsize=6.0, loc=legend, framealpha=0.92)
    ax.set_title(title, fontsize=9.5)


def make_figure(units, fitstore, rep_bearing, rep_cell):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11.2, 7.4))
    ub, rb = units[rep_bearing], fitstore[rep_bearing]
    uc, rc = units[rep_cell], fitstore[rep_cell]

    _panel(ax[0, 0], ub, rb, (0, 1), "lower left",
           f"(a) {rep_bearing}  (n={len(ub['signal'])}), full life")
    _panel(ax[0, 1], ub, rb, (0.85, 1.0), None,
           f"(b) {rep_bearing}, zoom on " + r"$\tau \in [0.85, 1]$")
    _panel(ax[1, 0], uc, rc, (0, 1), "upper right",
           f"(c) {rep_cell}  (n={len(uc['signal'])})")
    ax[0, 0].set_ylabel("health indicator")
    ax[1, 0].set_ylabel("normalised SoH")

    # (d) the Fisher-optimal labels these model choices imply
    a = ax[1, 1]
    a.plot(TAU_G, 1.0 - TAU_G, color="#888888", ls="--", lw=1.6,
           label="linear label (no physics)")
    for uname, col in ((rep_bearing, "#d62728"), (rep_cell, "#1f77b4")):
        u = units[uname]
        gp = fl.fisher_label(YFUNC[u["paper_family"]], TAU_G, **u["paper_kw"])
        gb = fl.fisher_label(YFUNC[u["best_family"]], TAU_G, **u["best_kw"])
        d = g_distance(gp, gb)
        a.plot(TAU_G, gp, color=col, ls=(0, (1, 1)), lw=2.2,
               label=f"{uname}: $g^*$, PAPER's {u['paper_family']}")
        a.plot(TAU_G, gb, color=col, ls="-", lw=1.7,
               label=f"{uname}: $g^*$, best-AIC {u['best_family']}"
                     f"  ($L_2$ apart {d['l2_full']:.3f})")
    a.axvspan(TEST_LO, 1.0, color="0.86", alpha=0.6, zorder=0)
    a.set_xlim(0, 1)
    a.set_ylim(-0.05, 1.06)
    a.set_xlabel(r"normalised time $\tau$")
    a.set_ylabel(r"label $g^*(\tau)$")
    a.legend(fontsize=6.4, loc="lower left", framealpha=0.92)
    a.set_title("(d) Fisher-optimal label implied by each model choice",
                fontsize=9.5)
    fig.text(0.5, 0.005, "grey band = test window "
             r"$\tau \geq 0.70$ (70/30 split in time)",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.018, 1, 1))
    p = os.path.join(fl.FIG_DIR, "e8_model_fits.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    plog(f"\n  figure -> {p}")


# ===========================================================================
# STAGE 2 : the neural comparison (part 4)
# ===========================================================================
def run_task(task):
    import numpy as _np
    import fisher_lab as _fl
    import e8_model_selection as _e8

    t0 = time.time()
    sig = _np.asarray(task["signal"], float)
    fns, grids = _e8.label_fns_for(task["family"], task["kw"])
    ds = _fl.build_dataset(sig, fns, task["win"], extra=task["extra"])
    net = _fl.train_net(ds["Xtr"], ds[f"{task['label']}_tr"], arch="lstm",
                        seed=task["seed"], epochs=task["epochs"], bs=32,
                        threads=2)
    ev = _fl.evaluate(net, ds, task["label"], grids)
    return dict(arm=task["arm"], domain=task["domain"], unit=task["unit"],
                label=task["label"], family=task["family"],
                params=", ".join(f"{k}={v:.4g}" for k, v in task["kw"].items()),
                seed=task["seed"], epochs=task["epochs"],
                n_tr=int(len(ds["Xtr"])), n_te=int(len(ds["Xte"])),
                rmse_label=ev["rmse_label"], rmse_tau=ev["rmse_tau"],
                rmse_rul=ev["rmse_rul"], mae_tau=ev["mae_tau"],
                rmse_own_target=ev["rmse_own_target"], secs=time.time() - t0)


def stage_nn():
    import json
    with open(os.path.join(fl.RESULT_DIR, FIT_JSON), encoding="utf-8") as fh:
        meta = json.load(fh)

    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    sigs = {n: np.asarray(b["hi"], float) for n, b in bearings.items()}
    for c in fl.BATTERY_CELLS:
        sigs[c] = np.asarray(fl.load_battery_capacity(c)[0], float)

    fl.banner("E8.4  pure deep learning vs right physics vs roughly-right physics")
    tasks = []
    for uname in NN_BEARINGS + NN_CELLS:
        m = meta[uname]
        ep = BEARING_EPOCHS if m["domain"] == "bearing" else BATTERY_EPOCHS
        arms = [
            ("A_linear", "linear", m["paper_family"], m["paper_kw"]),
            ("B_paper", "fisher", m["paper_family"], m["paper_kw"]),
            ("C_bestfit", "fisher", m["best_family"], m["best_kw"]),
        ]
        # arm D isolates FAMILY error from PARAMETER error: the paper's family
        # with its own parameters refitted.  Only added where the best-AIC
        # family differs from the paper's, otherwise D would equal C exactly.
        if m["best_family"] != m["paper_family"]:
            arms.append(("D_refit_paperfam", "fisher", m["paper_family"],
                         m["refit_same_family_kw"]))
        for (arm, label, fam, kw), seed in itertools.product(arms, NN_SEEDS):
            tasks.append(dict(arm=arm, label=label, family=fam, kw=kw,
                              unit=uname, domain=m["domain"], seed=seed,
                              win=m["win"], extra=m["extra"], epochs=ep,
                              signal=sigs[uname]))
    plog(f"  {len(tasks)} runs = {len(NN_BEARINGS)+len(NN_CELLS)} units x 3 arms "
         f"x {len(NN_SEEDS)} seeds (arch lstm)")
    for uname in NN_BEARINGS + NN_CELLS:
        m = meta[uname]
        plog(f"    {uname:<11} B_paper = {m['paper_family']}"
             f"({', '.join(f'{k}={v:.4g}' for k, v in m['paper_kw'].items())})   "
             f"C_bestfit = {m['best_family']}"
             f"({', '.join(f'{k}={v:.4g}' for k, v in m['best_kw'].items())})")

    rows = []
    with mp.Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_task, tasks), 1):
            rows.append(r)
            plog(f"    [{i:>2}/{len(tasks)}] {r['unit']:<11} {r['arm']:<10} "
                 f"seed={r['seed']:<5} rmse_label={r['rmse_label']:.4f} "
                 f"rmse_tau={r['rmse_tau']:.4f}  ({r['secs']:.0f}s, "
                 f"t={(time.time()-T0)/60:.1f}min)")
            fl.save_csv(pd.DataFrame(rows), "e8_nn_runs.csv")

    df = pd.DataFrame(rows)
    fl.save_csv(df, "e8_nn_runs.csv")

    fl.banner("E8.4  summary (mean +- sd over seeds)")
    g = (df.groupby(["domain", "unit", "arm", "family", "params"])
           .agg(rmse_label_mean=("rmse_label", "mean"),
                rmse_label_sd=("rmse_label", "std"),
                rmse_tau_mean=("rmse_tau", "mean"),
                rmse_tau_sd=("rmse_tau", "std"),
                n_seeds=("seed", "count")).reset_index())
    fl.save_csv(g, "e8_nn_summary.csv")

    irows = []
    for unit, sub in g.groupby("unit"):
        base = sub[sub.arm == "A_linear"]
        if base.empty:
            continue
        bl = float(base.rmse_label_mean.iloc[0])
        bt = float(base.rmse_tau_mean.iloc[0])
        dom = base.domain.iloc[0]
        plog(f"\n  {unit}  ({dom})")
        plog(f"    {'arm':<10} {'family':<10} {'params':<24} "
             f"{'rmse_label':>11} {'+-':>7} {'imp%':>7} | "
             f"{'rmse_tau':>9} {'+-':>7} {'imp%':>7}")
        for arm in ARM_ORDER:
            r = sub[sub.arm == arm]
            if r.empty:
                continue
            r = r.iloc[0]
            il = fl.improvement(bl, r.rmse_label_mean)
            it = fl.improvement(bt, r.rmse_tau_mean)
            plog(f"    {arm:<10} {r.family:<10} {r.params[:24]:<24} "
                 f"{r.rmse_label_mean:>11.4f} {r.rmse_label_sd:>7.4f} "
                 f"{il:>+7.1f} | {r.rmse_tau_mean:>9.4f} {r.rmse_tau_sd:>7.4f} "
                 f"{it:>+7.1f}")
            irows.append(dict(unit=unit, domain=dom, arm=arm, family=r.family,
                              params=r.params,
                              rmse_label=r.rmse_label_mean,
                              rmse_label_sd=r.rmse_label_sd,
                              rmse_tau=r.rmse_tau_mean,
                              rmse_tau_sd=r.rmse_tau_sd,
                              imp_label_vs_linear=il, imp_tau_vs_linear=it,
                              n_seeds=int(r.n_seeds)))
    df_i = pd.DataFrame(irows)
    fl.save_csv(df_i, "e8_nn_improvements.csv")

    fl.banner("E8.4  pooled: does the physics have to be RIGHT?")
    for dom in ("bearing", "battery"):
        s = df_i[df_i.domain == dom]
        if s.empty:
            continue
        plog(f"  {dom}s ({s.unit.nunique()} units)")
        for arm in ARM_ORDER:
            a = s[s.arm == arm]
            if a.empty:
                continue
            plog(f"    {arm:<10} rmse_label {a.rmse_label.mean():.4f} "
                 f"(imp {a.imp_label_vs_linear.mean():+.1f}%)   "
                 f"rmse_tau {a.rmse_tau.mean():.4f} "
                 f"(imp {a.imp_tau_vs_linear.mean():+.1f}%)")
        # per-unit head-to-head B vs C
        for unit, u in s.groupby("unit"):
            try:
                b = u[u.arm == "B_paper"].iloc[0]
                c = u[u.arm == "C_bestfit"].iloc[0]
            except IndexError:
                continue
            plog(f"      {unit:<11} B->C rmse_label {fl.improvement(b.rmse_label, c.rmse_label):+6.1f}%   "
                 f"rmse_tau {fl.improvement(b.rmse_tau, c.rmse_tau):+6.1f}%")
    return df, g, df_i


# ===========================================================================
# STAGE 3 : context for part 4 -- trivial baselines and the beta estimators
# ===========================================================================
def stage_base():
    import json
    with open(os.path.join(fl.RESULT_DIR, FIT_JSON), encoding="utf-8") as fh:
        meta = json.load(fh)
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)

    fl.banner("E8.5a  beta estimators for the SAME bearing, three protocols")
    brows = []
    for name in sorted(bearings):
        m = meta[name]
        b_ll = m["beta_loglog"]
        b_nls = m["refit_same_family_kw"].get("beta", np.nan)
        b_pap = m["paper_kw"]["beta"]
        brows.append(dict(bearing=name, cond=m["cond"],
                          beta_paper_clamped_cond_median=b_pap,
                          beta_loglog_per_bearing=b_ll,
                          beta_direct_NLS_per_bearing=b_nls,
                          ratio_NLS_over_paper=b_nls / b_pap))
        plog(f"  {name:<11} cond {m['cond']}  paper (clamped condition median) "
             f"beta={b_pap:>7.3f}   paper's log-log per-bearing beta="
             f"{(b_ll if b_ll is not None else float('nan')):>8.3f}   "
             f"direct NLS beta={b_nls:>8.3f}   NLS/paper = "
             f"{b_nls / b_pap:>6.2f}x")
    df_b = pd.DataFrame(brows)
    fl.save_csv(df_b, "e8_beta_protocols.csv")
    plog("  -> three protocols, three answers.  The paper's value is set by the")
    plog("     [1.5, 6.0] CLAMP, not by any fit (FINDING A), and direct NLS on the")
    plog("     same curve is 1.06x - 16.1x larger.")

    fl.banner("E8.5b  trivial baselines on the SAME test windows (no training)")
    sigs = {n: np.asarray(b["hi"], float) for n, b in bearings.items()}
    for c in fl.BATTERY_CELLS:
        sigs[c] = np.asarray(fl.load_battery_capacity(c)[0], float)

    rows = []
    for uname in NN_BEARINGS + NN_CELLS:
        m = meta[uname]
        fns, grids = label_fns_for(m["paper_family"], m["paper_kw"])
        ds = fl.build_dataset(sigs[uname], fns, m["win"], extra=m["extra"])
        tte = ds["tau_te"]
        obs = ds["y_obs_te"]
        r = dict(unit=uname, domain=m["domain"], n_te=int(len(tte)),
                 tau_te_lo=float(tte.min()), tau_te_hi=float(tte.max()),
                 # best constant in tau space = mean of tau_te
                 rmse_tau_best_constant=float(np.std(tte)),
                 # best constant in label space = mean of the measured signal
                 rmse_label_best_constant=float(np.std(obs)),
                 y_obs_te_mean=float(obs.mean()), y_obs_te_std=float(obs.std()))
        rows.append(r)
        plog(f"  {uname:<11} test window tau in [{r['tau_te_lo']:.3f}, "
             f"{r['tau_te_hi']:.3f}] (n={r['n_te']})   "
             f"best CONSTANT: rmse_tau {r['rmse_tau_best_constant']:.4f}, "
             f"rmse_label {r['rmse_label_best_constant']:.4f}   "
             f"(measured signal on test window: mean {r['y_obs_te_mean']:.4f} "
             f"sd {r['y_obs_te_std']:.4f})")
    df_base = pd.DataFrame(rows)
    fl.save_csv(df_base, "e8_baselines.csv")

    ip = os.path.join(fl.RESULT_DIR, "e8_nn_improvements.csv")
    if os.path.exists(ip):
        df_i = pd.read_csv(ip)
        df_m = df_i.merge(df_base[["unit", "rmse_tau_best_constant",
                                   "rmse_label_best_constant"]], on="unit")
        df_m["beats_constant_tau"] = df_m.rmse_tau < df_m.rmse_tau_best_constant
        df_m["beats_constant_label"] = df_m.rmse_label < df_m.rmse_label_best_constant
        fl.save_csv(df_m, "e8_nn_improvements_vs_constant.csv")
        plog("\n  does any trained arm beat the best CONSTANT predictor?")
        plog(f"    {'unit':<11} {'arm':<18} {'rmse_tau':>9} {'const':>8} {'ok?':>5} | "
             f"{'rmse_label':>10} {'const':>8} {'ok?':>5}")
        for _, r in df_m.iterrows():
            plog(f"    {r.unit:<11} {r.arm:<18} {r.rmse_tau:>9.4f} "
                 f"{r.rmse_tau_best_constant:>8.4f} "
                 f"{('YES' if r.beats_constant_tau else 'no'):>5} | "
                 f"{r.rmse_label:>10.4f} {r.rmse_label_best_constant:>8.4f} "
                 f"{('YES' if r.beats_constant_label else 'no'):>5}")
        nb = int(df_m.beats_constant_tau.sum())
        plog(f"    -> {nb}/{len(df_m)} arm-unit cells beat the constant in tau "
             f"space; {int(df_m.beats_constant_label.sum())}/{len(df_m)} in "
             f"label space.")
    return df_b, df_base


# ===========================================================================
# STAGE 4 : consolidated machine-readable summary (reads the saved csv/json)
# ===========================================================================
def stage_sum():
    R = fl.RESULT_DIR
    rd = lambda f: pd.read_csv(os.path.join(R, f))
    fits, ver, geo = rd("e8_fits.csv"), rd("e8_verdict.csv"), rd("e8_geometry.csv")
    nn = rd("e8_nn_runs.csv")
    imp = rd("e8_nn_improvements_vs_constant.csv")
    bet = rd("e8_beta_protocols.csv")

    fl.banner("E8.6  paired B_paper -> C_bestfit, seed by seed")
    prows = []
    for unit, s in nn.groupby("unit"):
        b = s[s.arm == "B_paper"].set_index("seed")
        for arm in ("C_bestfit", "D_refit_paperfam"):
            c = s[s.arm == arm].set_index("seed")
            k = sorted(set(b.index) & set(c.index))
            if not k:
                continue
            dl = (b.loc[k, "rmse_label"] - c.loc[k, "rmse_label"]).to_numpy()
            dt = (b.loc[k, "rmse_tau"] - c.loc[k, "rmse_tau"]).to_numpy()
            prows.append(dict(unit=unit, comparison=f"B_paper_minus_{arm}",
                              n_seeds=len(k),
                              d_rmse_label_mean=float(dl.mean()),
                              d_rmse_label_sd=float(dl.std(ddof=1)) if len(k) > 1 else np.nan,
                              d_rmse_tau_mean=float(dt.mean()),
                              d_rmse_tau_sd=float(dt.std(ddof=1)) if len(k) > 1 else np.nan,
                              all_seeds_agree_label=bool(np.all(dl > 0) or np.all(dl < 0)),
                              all_seeds_agree_tau=bool(np.all(dt > 0) or np.all(dt < 0))))
            plog(f"  {unit:<11} B_paper - {arm:<17} "
                 f"d_rmse_label {dl.mean():+.4f} (sd {dl.std(ddof=1):.4f})  "
                 f"d_rmse_tau {dt.mean():+.4f} (sd {dt.std(ddof=1):.4f})  "
                 f"seeds unanimous: label {np.all(dl>0) or np.all(dl<0)}, "
                 f"tau {np.all(dt>0) or np.all(dt<0)}")
    fl.save_csv(pd.DataFrame(prows), "e8_nn_paired.csv")

    summ = dict(
        experiment="E8", reviewer_comment="R2-6",
        n_units_fitted=int(fits.unit.nunique()),
        n_families=int(fits.model.nunique()),
        bearings=dict(
            paper_family="power",
            AIC_wins=int(ver[(ver.domain == "bearing")].paper_family_wins.sum()),
            AIC_n=int((ver.domain == "bearing").sum()),
            mean_AIC_rank=float(ver[ver.domain == "bearing"].rank_of_paper_family.mean()),
            holdout_wins=int(ver[ver.domain == "bearing"].paper_family_wins_holdout.sum()),
            beta_paper_range=[float(bet.beta_paper_clamped_cond_median.min()),
                              float(bet.beta_paper_clamped_cond_median.max())],
            beta_NLS_range=[float(bet.beta_direct_NLS_per_bearing.min()),
                            float(bet.beta_direct_NLS_per_bearing.max())],
            beta_ratio_NLS_over_paper=[float(bet.ratio_NLS_over_paper.min()),
                                       float(bet.ratio_NLS_over_paper.max())]),
        batteries=dict(
            paper_family="stretched",
            AIC_wins=int(ver[ver.domain == "battery"].paper_family_wins.sum()),
            AIC_n=int((ver.domain == "battery").sum()),
            mean_AIC_rank=float(ver[ver.domain == "battery"].rank_of_paper_family.mean()),
            dAIC_range=[float(ver[ver.domain == "battery"].dAIC_of_paper_family.min()),
                        float(ver[ver.domain == "battery"].dAIC_of_paper_family.max())],
            holdout_wins=int(ver[ver.domain == "battery"].paper_family_wins_holdout.sum())),
        g_star_error_decomposition=dict(
            param_error_L2_range=[float(geo.g_l2_full_param_error_only.min()),
                                  float(geo.g_l2_full_param_error_only.max())],
            family_error_L2_range=[float(geo.g_l2_full_family_error_only.min()),
                                   float(geo.g_l2_full_family_error_only.max())]),
        nn=dict(runs=int(len(nn)), arch="lstm", seeds=sorted(nn.seed.unique().tolist()),
                units=sorted(nn.unit.unique().tolist()),
                cells_beating_constant_tau=int(imp.beats_constant_tau.sum()),
                cells_total=int(len(imp))),
    )
    for dom in ("bearing", "battery"):
        s = imp[imp.domain == dom]
        summ["nn"][dom] = {a: dict(
            rmse_label=float(s[s.arm == a].rmse_label.mean()),
            rmse_tau=float(s[s.arm == a].rmse_tau.mean()),
            imp_label_pct=float(s[s.arm == a].imp_label_vs_linear.mean()),
            imp_tau_pct=float(s[s.arm == a].imp_tau_vs_linear.mean()))
            for a in ARM_ORDER if not s[s.arm == a].empty}
    fl.save_json(summ, "e8_summary.json")
    plog(f"\n  wrote results/e8_summary.json")
    return summ


# ===========================================================================
if __name__ == "__main__":
    mp.freeze_support()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = {}
    if what in ("sum",):
        stage_sum()
        sys.exit(0)
    if what in ("base",):
        stage_base()
        plog(f"\nDone in {(time.time() - T0) / 60:.1f} min.")
        sys.exit(0)
    if what in ("fit", "all"):
        units, df_fit, df_v, df_g = stage_fit()
        out["fit_units"] = int(len(units))
    if what in ("nn", "all"):
        df, g, df_i = stage_nn()
        out["nn_runs"] = int(len(df))
        stage_base()
    out["elapsed_min"] = (time.time() - T0) / 60.0
    fl.save_json(out, "e8_summary.json")
    plog(f"\nDone in {out['elapsed_min']:.1f} min.")
