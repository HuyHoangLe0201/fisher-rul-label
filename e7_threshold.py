"""
E7 -- failure threshold criterion (reviewer comment R2-5:
"clarify the criterion for determining the equipment failure threshold under
the proposed framework").

Three parts:

  E7.1  DEFINITIONS. Write down, per dataset, exactly how the failure threshold
        is defined, how it induces the normalised time tau, and how the label
        boundary conditions g(0)=1, g(1)=0 follow. Two *distinct* anchoring
        conventions are made explicit, because the submitted pipeline silently
        mixes them:
          ARM A "record-anchored"  (what fisher_lab / the submitted paper do)
                threshold sets the HEALTH scale only; tau = i/(N_rec-1) where
                N_rec is the length of the *available record*.
          ARM B "threshold-anchored" (proposed, self-consistent)
                threshold sets BOTH the health scale and the time scale: the
                record is truncated at the first threshold crossing N_thr and
                tau = i/N_thr, so tau=1 <=> the failure threshold.

  E7.2  BATTERY threshold sensitivity: 4 NASA cells x eol_frac in
        {0.70,0.75,0.80,0.85} x {linear, fisher, physics} x LSTM x 3 seeds,
        with (alpha_b, b) REFITTED for every (cell, threshold, arm).

  E7.3  BEARING health-indicator / smoothing sensitivity: 5 defensible HI
        constructions, beta + CVI + Delta for all 6 Learning_set bearings,
        and full training on 3 bearings (one per operating condition) for 3
        of the constructions.

  E7.4  verdict + the text the paper should add.

Run:
    python e7_threshold.py --stage defs
    python e7_threshold.py --stage battery
    python e7_threshold.py --stage bearing
    python e7_threshold.py --stage fig
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import fisher_lab as fl

TAU_G = fl.TAU_FINE
EPOCHS_BATT = 80
EPOCHS_BEAR = 60           # matches the verified reproduction run (0.1604/0.0843)
SEEDS = [42, 7, 13]
BATT_LABELS = ["linear", "fisher", "physics"]
BEAR_LABELS = ["linear", "fisher"]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85]
ARCH = "lstm"
THREADS = 2
TRAIN_BEARINGS = ["Bearing1_1", "Bearing2_2", "Bearing3_1"]
TRAIN_HI_VARIANTS = ["A_env_sg21", "B_nonmono_sg21", "E_alarm3x_trunc"]
BASELINE_FRAC = 0.10       # first 10% of the record defines the healthy baseline
ALARM_K = 3.0              # alarm at 3 x baseline RMS (ISO-13373-style rule)


# ===========================================================================
# E7.1  the definitions, verbatim, so a reader can reproduce them
# ===========================================================================
DEFINITIONS = {
    "general": [
        "A run-to-failure record for unit u is a sequence of condition-monitoring",
        "cycles i = 0..N_rec-1 with a scalar degradation observable z_i (battery:",
        "discharge capacity C_i in Ah; bearing: per-acquisition RMS of the",
        "horizontal+vertical accelerometer pair, r_i = sqrt(mean(a_h^2 + a_v^2)) in g).",
        "A failure threshold is a pair (z_thr, z_0): z_0 is the healthy reference and",
        "z_thr the value at which the unit is declared failed. It induces",
        "    h_i = clip((z_i - z_thr) / (z_0 - z_thr), 0, 1)   [batteries, z decreasing]",
        "    h_i = clip(1 - (e_i - e_0) / (z_thr - e_0), 0, 1)  [bearings, z increasing]",
        "so that h = 1 at the healthy reference and h = 0 at the threshold.",
        "Normalised time is tau_i = i / i_end. The choice of i_end is the crux of R2-5:",
        "  ARM A record-anchored   i_end = N_rec - 1 (last available cycle).",
        "  ARM B threshold-anchored i_end = N_thr = min{ i : z_i crosses z_thr },",
        "                          and the record is truncated at N_thr.",
        "Only ARM B makes tau = 1 coincide with the failure event. The label boundary",
        "conditions of Theorem 1, g(0)=1 and g(1)=0, are statements about tau, so they",
        "are consistent with the measured health h only under ARM B; under ARM A",
        "g(1)=0 is imposed at the end of the *record*, which is generally NOT the",
        "failure instant.",
    ],
    "battery": [
        "z_i = discharge capacity C_i of discharge cycle i (NASA PCoE, .mat field",
        "cycle[i].data.Capacity, discharge cycles only, in acquisition order).",
        "z_0 = C_nom := C_0, the capacity of the FIRST discharge cycle of the record",
        "      (not the datasheet 2 Ah rating).",
        "z_thr = C_eol := eol_frac * C_nom, with eol_frac = 0.80 in the submitted paper",
        "      (i.e. the classical 80%-of-nominal end-of-life criterion; IEEE 1188 /",
        "      SAE J2288 style).",
        "SoH_i = clip((C_i - C_eol) / (C_nom - C_eol), 0, 1).",
        "ARM A (submitted): tau_i = i/(N_rec-1) over ALL discharge cycles.",
        "ARM B (proposed):  N_eol = first i with C_i <= C_eol; keep i = 0..N_eol;",
        "                   tau_i = i/N_eol, so SoH(tau=1) = 0 exactly and there is no",
        "                   interior saturation.",
        "Physics: SoH*(tau) = (exp(-a_b tau^b) - exp(-a_b)) / (1 - exp(-a_b)),",
        "         (a_b, b) by bounded least squares on (tau_i, SoH_i) of the SAME arm",
        "         and the SAME threshold -- refitting is mandatory, because changing",
        "         eol_frac changes both the vertical scale and (arm B) the time scale.",
        "Windowing: win = 30 discharge cycles, 70/30 chronological train/test split.",
    ],
    "bearing": [
        "z_i = per-acquisition RMS r_i (10 s at 25.6 kHz per acquisition, one",
        "      acquisition every 10 s; PRONOSTIA / IEEE PHM 2012).",
        "The rig itself stops when the raw vibration amplitude exceeds 20 g, so the",
        "physical failure threshold is an amplitude limit, not an RMS limit, and the",
        "RMS value at that instant differs from bearing to bearing (here 1.79-7.80 g",
        "RMS on the smoothed envelope).",
        "SUBMITTED construction (fl.monotone_hi): r -> Savitzky-Golay(win=21, poly=3)",
        "      -> monotone envelope e_i = cummax(r_s) -> HI_i = clip(1 - (e_i - e_0) /",
        "      (e_{N-1} - e_0), 0, 1), tau_i = i/(N_rec-1).",
        "      => the threshold is IMPLICIT and per-unit: it is whatever the smoothed",
        "      envelope happens to reach on the last cycle of that particular record.",
        "      HI(1)=0 therefore holds by construction, for every unit, whatever the",
        "      true damage state -- it is a normalisation, not a criterion.",
        "ALTERNATIVE tested here (E_alarm3x_trunc): explicit rule-based threshold",
        "      r_thr = 3 x r_base with r_base = median of the first 10% of the record;",
        "      truncate at the first crossing N_thr, tau_i = i/N_thr.",
        "Physics: y*(tau) = 1 - tau^beta (Paris law); beta = per-operating-condition",
        "      median of the per-bearing log-log fits, clamped to [1.5, 6.0].",
        "Windowing: win = 20 acquisitions, 70/30 chronological train/test split.",
    ],
}


def print_definitions():
    fl.banner("E7.1  failure-threshold definitions (the text R2-5 asks for)")
    for k in ("general", "battery", "bearing"):
        print(f"--- {k} ---")
        for line in DEFINITIONS[k]:
            print("  " + line)
        print()


# ===========================================================================
# helpers
# ===========================================================================
def delta_batt(ab, b, tau=TAU_G):
    """Misspecification gap Delta = int_0^1 (y_lin - y*)^2 dtau."""
    return float(np.trapezoid((fl.y_linear(tau) - fl.y_battery(tau, ab, b)) ** 2, tau))


def gof(sig, y_func, **kw):
    tau = np.linspace(0.0, 1.0, len(sig))
    pred = y_func(tau, **kw)
    sse = float(np.sum((sig - pred) ** 2))
    tot = float(np.sum((sig - np.mean(sig)) ** 2)) + 1e-12
    return dict(sse=sse, r2=1.0 - sse / tot)


def run_one(ds, grids, label, seed, epochs, arch=ARCH):
    net = fl.train_net(ds["Xtr"], ds[f"{label}_tr"], arch=arch, seed=seed,
                       epochs=epochs, threads=THREADS)
    m = fl.evaluate(net, ds, label, grids, tau_grid=TAU_G)
    return {k: v for k, v in m.items() if k not in ("pred", "tau_hat")}


# ===========================================================================
# E7.2  battery threshold sensitivity
# ===========================================================================
def battery_configs():
    """(cell, eol_frac, arm) -> dict(soh, caps, feasible, ...) for every config."""
    cfgs = []
    for cell in fl.BATTERY_CELLS:
        _, caps = fl.load_battery_capacity(cell)      # raw capacities
        c_nom = float(caps[0])
        for ef in THRESHOLDS:
            c_eol = ef * c_nom
            below = np.where(caps <= c_eol)[0]
            n_eol = int(below[0]) if below.size else -1

            # ---- ARM A : record-anchored (submitted) -------------------
            soh_a = np.clip((caps - c_eol) / (c_nom - c_eol + 1e-8), 0.0, 1.0)
            cfgs.append(dict(cell=cell, eol_frac=ef, arm="A_record",
                             c_nom=c_nom, c_eol=c_eol, n_eol=n_eol,
                             soh=soh_a, n_cycles=len(soh_a),
                             tau_eol=(n_eol / (len(caps) - 1)) if n_eol >= 0 else np.nan,
                             reaches_zero=bool(soh_a.min() <= 1e-9),
                             soh_min=float(soh_a.min()),
                             frac_saturated=float(np.mean(soh_a <= 1e-9)),
                             feasible=True))

            # ---- ARM B : threshold-anchored (proposed) ------------------
            if n_eol >= 0:
                caps_t = caps[: n_eol + 1]
                soh_b = np.clip((caps_t - c_eol) / (c_nom - c_eol + 1e-8), 0.0, 1.0)
                feas = len(soh_b) >= fl.BATTERY_WIN + 6
                cfgs.append(dict(cell=cell, eol_frac=ef, arm="B_threshold",
                                 c_nom=c_nom, c_eol=c_eol, n_eol=n_eol,
                                 soh=soh_b, n_cycles=len(soh_b),
                                 tau_eol=1.0,
                                 reaches_zero=bool(soh_b.min() <= 1e-9),
                                 soh_min=float(soh_b.min()),
                                 frac_saturated=float(np.mean(soh_b <= 1e-9)),
                                 feasible=feas))
            else:
                cfgs.append(dict(cell=cell, eol_frac=ef, arm="B_threshold",
                                 c_nom=c_nom, c_eol=c_eol, n_eol=-1,
                                 soh=None, n_cycles=0, tau_eol=np.nan,
                                 reaches_zero=False, soh_min=np.nan,
                                 frac_saturated=np.nan, feasible=False))
    return cfgs


def stage_battery():
    fl.banner("E7.2a  battery threshold feasibility + refitted physics parameters")
    cfgs = battery_configs()
    par_rows, keep = [], []
    for c in cfgs:
        row = dict(cell=c["cell"], eol_frac=c["eol_frac"], arm=c["arm"],
                   C_nom=c["c_nom"], C_eol=c["c_eol"], n_eol=c["n_eol"],
                   tau_of_eol=c["tau_eol"], n_cycles=c["n_cycles"],
                   soh_min=c["soh_min"], soh_reaches_zero=c["reaches_zero"],
                   frac_record_saturated=c["frac_saturated"],
                   feasible=c["feasible"])
        if not c["feasible"] or c["soh"] is None:
            row.update(ab=np.nan, b=np.nan, r2=np.nan, CVI=np.nan, Delta=np.nan,
                       n_win=0, n_test=0, note="INFEASIBLE: threshold never crossed"
                       if c["n_eol"] < 0 else "INFEASIBLE: too few cycles after truncation")
            par_rows.append(row)
            print(f"  {c['cell']} ef={c['eol_frac']:.2f} {c['arm']:<12} "
                  f"-> {row['note']}")
            continue

        soh = c["soh"]
        fit = fl.fit_battery_params(soh)
        kw = dict(ab=fit["ab"], b=fit["b"])
        cvi = fl.compute_CVI(fl.y_battery, fl.TAU, **kw)
        dlt = delta_batt(**kw)
        n_win = max(len(soh) - fl.BATTERY_WIN, 0)
        n_test = n_win - int(0.7 * n_win)
        g_f = fl.fisher_label(fl.y_battery, TAU_G, **kw)
        sep = float(np.sqrt(np.mean((g_f - fl.y_linear(TAU_G)) ** 2)))
        row.update(ab=kw["ab"], b=kw["b"], r2=fit["r2"], CVI=cvi, Delta=dlt,
                   ab_at_lower_bound=bool(kw["ab"] <= 1.1e-3),
                   label_sep_fisher_vs_linear=sep,
                   n_win=n_win, n_test=n_test,
                   shape="convex/late-knee" if kw["b"] > 1 else "concave/early-knee",
                   note="ok" if n_test >= 10 else "few test points")
        par_rows.append(row)
        keep.append(dict(c, fit=kw))
        print(f"  {c['cell']} ef={c['eol_frac']:.2f} {c['arm']:<12} "
              f"n={len(soh):>4} n_test={n_test:>3}  a_b={kw['ab']:5.2f} b={kw['b']:5.3f} "
              f"R2={fit['r2']:+.4f}  CVI={cvi:5.2f}  Delta={dlt:.4f}  "
              f"sat={100*c['frac_saturated']:4.1f}%  min_SoH={c['soh_min']:.3f}  "
              f"|g*-g_lin|={sep:.4f}")

    df_par = pd.DataFrame(par_rows)
    fl.save_csv(df_par, "e7_battery_threshold_params.csv")

    fl.banner("E7.2b  battery training sweep "
              f"({ARCH}, epochs={EPOCHS_BATT}, seeds={SEEDS}, labels={BATT_LABELS})")
    rows = []
    t0 = time.time()
    for c in keep:
        fns, grids = fl.standard_label_fns("battery", tau_grid=TAU_G, **c["fit"])
        ds = fl.build_dataset(c["soh"], fns, win=fl.BATTERY_WIN, extra="battery")
        yo, tt = ds["y_obs_te"], ds["tau_te"]
        diag = dict(n_test=len(yo),
                    tau_test_lo=float(tt.min()), tau_test_hi=float(tt.max()),
                    frac_test_saturated=float(np.mean(yo <= 1e-9)),
                    y_obs_te_std=float(yo.std()),
                    rmse_label_const0=fl.rmse(np.zeros_like(yo), yo),
                    rmse_tau_constmean=fl.rmse(np.full_like(tt, tt.mean()), tt))
        for lab in BATT_LABELS:
            for sd in SEEDS:
                m = run_one(ds, grids, lab, sd, EPOCHS_BATT)
                rows.append(dict(cell=c["cell"], eol_frac=c["eol_frac"], arm=c["arm"],
                                 label=lab, seed=sd, ab=c["fit"]["ab"], b=c["fit"]["b"],
                                 **diag, **m))
        print(f"  done {c['cell']} ef={c['eol_frac']:.2f} {c['arm']:<12} "
              f"n_test={diag['n_test']:>3} sat_test={100*diag['frac_test_saturated']:5.1f}% "
              f"[{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    fl.save_csv(df, "e7_battery_runs.csv")

    # ---- aggregate ------------------------------------------------------
    g = (df.groupby(["cell", "eol_frac", "arm", "label"])
           .agg(rmse_label=("rmse_label", "mean"),
                rmse_label_sd=("rmse_label", "std"),
                rmse_tau=("rmse_tau", "mean"),
                rmse_tau_sd=("rmse_tau", "std"),
                mae_tau=("mae_tau", "mean"),
                rmse_own=("rmse_own_target", "mean"),
                n_test=("n_test", "first"),
                frac_test_sat=("frac_test_saturated", "first"),
                rmse_label_const0=("rmse_label_const0", "first"),
                rmse_tau_constmean=("rmse_tau_constmean", "first"),
                n_seeds=("seed", "count"))
           .reset_index())
    fl.save_csv(g, "e7_battery_summary.csv")

    fl.banner("E7.2c  fisher vs linear per threshold (battery)")
    imp_rows = []
    for (cell, ef, arm), sub in g.groupby(["cell", "eol_frac", "arm"]):
        d = sub.set_index("label")
        if not {"linear", "fisher"} <= set(d.index):
            continue
        r = dict(cell=cell, eol_frac=ef, arm=arm, n_test=int(d["n_test"].iloc[0]),
                 frac_test_sat=float(d["frac_test_sat"].iloc[0]),
                 rmse_label_linear=d.loc["linear", "rmse_label"],
                 rmse_label_fisher=d.loc["fisher", "rmse_label"],
                 rmse_tau_linear=d.loc["linear", "rmse_tau"],
                 rmse_tau_fisher=d.loc["fisher", "rmse_tau"],
                 imp_label_pct=fl.improvement(d.loc["linear", "rmse_label"],
                                              d.loc["fisher", "rmse_label"]),
                 imp_tau_pct=fl.improvement(d.loc["linear", "rmse_tau"],
                                            d.loc["fisher", "rmse_tau"]))
        if "physics" in d.index:
            r.update(rmse_label_physics=d.loc["physics", "rmse_label"],
                     rmse_tau_physics=d.loc["physics", "rmse_tau"],
                     imp_tau_physics_pct=fl.improvement(d.loc["linear", "rmse_tau"],
                                                        d.loc["physics", "rmse_tau"]))
        imp_rows.append(r)
    df_imp = pd.DataFrame(imp_rows).sort_values(["arm", "cell", "eol_frac"])
    fl.save_csv(df_imp, "e7_battery_improvements.csv")

    for arm, sub in df_imp.groupby("arm"):
        print(f"\n  === {arm} ===")
        print(f"  {'cell':<7}{'ef':>6}{'nte':>5}{'satT':>7} "
              f"{'rmseL_lin':>10}{'rmseL_fis':>10}{'impL%':>8} "
              f"{'rmseT_lin':>10}{'rmseT_fis':>10}{'impT%':>8}")
        for _, r in sub.iterrows():
            print(f"  {r.cell:<7}{r.eol_frac:>6.2f}{int(r.n_test):>5}"
                  f"{100*r.frac_test_sat:>6.0f}% "
                  f"{r.rmse_label_linear:>10.4f}{r.rmse_label_fisher:>10.4f}"
                  f"{r.imp_label_pct:>+8.1f} "
                  f"{r.rmse_tau_linear:>10.4f}{r.rmse_tau_fisher:>10.4f}"
                  f"{r.imp_tau_pct:>+8.1f}")
        print(f"  arm mean improvement: label {sub.imp_label_pct.mean():+.1f}%   "
              f"tau {sub.imp_tau_pct.mean():+.1f}%   "
              f"(tau: {(sub.imp_tau_pct > 0).sum()}/{len(sub)} configs positive)")
    print(f"\n  total battery wall time {time.time()-t0:.0f}s")
    return df_par, df, g, df_imp


# ===========================================================================
# E7.3  bearing HI construction sensitivity
# ===========================================================================
def _sg(rms, win, poly=3):
    n = len(rms)
    w = int(win)
    if w % 2 == 0:
        w += 1
    w = min(w, n - 1 if n % 2 == 0 else n)
    if w < poly + 2 or n <= w:
        return np.asarray(rms, float).copy(), -1
    return savgol_filter(np.asarray(rms, float), w, poly), w


def hi_variants(rms):
    """5 defensible HI constructions. Returns {name: dict(hi, thr, n, ...)}."""
    rms = np.asarray(rms, float)
    n = len(rms)
    out = {}

    w_paper = max(min(21, n // 4 * 2 + 1), 5)
    rs21, _ = _sg(rms, w_paper)
    rs101, w101 = _sg(rms, 101)

    def _mono(sig, tag, sg_win):
        env = np.maximum.accumulate(sig)
        thr = float(env[-1])
        hi = np.clip(1.0 - (env - env[0]) / (thr - env[0] + 1e-8), 0.0, 1.0)
        return dict(hi=hi, thr=thr, thr_kind="implicit: final smoothed envelope",
                    sg_win=sg_win, truncated_at=n - 1, n=n, monotone=True,
                    nonmono_frac=0.0)

    out["A_env_sg21"] = _mono(rs21, "A", w_paper)          # == fl.monotone_hi
    out["C_env_sg101"] = _mono(rs101, "C", w101)
    out["D_env_raw"] = _mono(rms, "D", 0)

    # B: smoothed but NOT forced monotone
    thr_b = float(rs21[-1])
    hi_b = np.clip(1.0 - (rs21 - rs21[0]) / (thr_b - rs21[0] + 1e-8), 0.0, 1.0)
    out["B_nonmono_sg21"] = dict(
        hi=hi_b, thr=thr_b, thr_kind="implicit: final smoothed RMS",
        sg_win=w_paper, truncated_at=n - 1, n=n, monotone=False,
        nonmono_frac=float(np.mean(np.diff(hi_b) > 0)))

    # E: explicit rule-based alarm threshold + truncation at first crossing
    nb = max(int(BASELINE_FRAC * n), 5)
    base = float(np.median(rms[:nb]))
    thr_e = ALARM_K * base
    env = np.maximum.accumulate(rs21)
    cross = np.where(env >= thr_e)[0]
    k = int(cross[0]) if cross.size else n - 1
    k = max(k, 60)
    env_t = env[: k + 1]
    hi_e = np.clip(1.0 - (env_t - env_t[0]) / (thr_e - env_t[0] + 1e-8), 0.0, 1.0)
    out["E_alarm3x_trunc"] = dict(
        hi=hi_e, thr=thr_e,
        thr_kind=f"explicit: {ALARM_K:g} x baseline RMS (baseline = median first "
                 f"{100*BASELINE_FRAC:.0f}%)",
        sg_win=w_paper, truncated_at=k, n=k + 1, monotone=True,
        nonmono_frac=0.0, r_base=base,
        crossed=bool(cross.size), frac_record_kept=(k + 1) / n)
    return out


def stage_bearing():
    fl.banner("E7.3a  bearing HI constructions -- beta / CVI sensitivity (all 6 bearings)")
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    names = sorted(bearings)
    VAR = ["A_env_sg21", "B_nonmono_sg21", "C_env_sg101", "D_env_raw",
           "E_alarm3x_trunc"]

    # sanity: variant A must equal the harness HI exactly
    v0 = hi_variants(bearings[names[0]]["rms"])["A_env_sg21"]["hi"]
    chk = float(np.abs(v0 - bearings[names[0]]["hi"]).max())
    print(f"  sanity: |A_env_sg21 - fl.monotone_hi|_max = {chk:.2e} (must be 0)")

    per, HI = [], {}
    for nm in names:
        HI[nm] = hi_variants(bearings[nm]["rms"])
        for v in VAR:
            d = HI[nm][v]
            br = fl.estimate_beta(d["hi"])
            per.append(dict(bearing=nm, cond=bearings[nm]["cond"], variant=v,
                            n_cycles=d["n"], sg_win=d["sg_win"],
                            threshold_rms=d["thr"], threshold_kind=d["thr_kind"],
                            frac_record_kept=d.get("frac_record_kept", 1.0),
                            nonmono_frac=d["nonmono_frac"],
                            hi_end=float(d["hi"][-1]),
                            frac_hi_zero=float(np.mean(d["hi"] <= 1e-9)),
                            beta_raw=(np.nan if br is None else br)))
    df_per = pd.DataFrame(per)

    # per-condition median clamped beta, per variant (the paper's protocol)
    cond_beta = {}
    for v in VAR:
        sub = df_per[df_per.variant == v]
        fake = {r.bearing: dict(beta_raw=(None if not np.isfinite(r.beta_raw)
                                          else r.beta_raw), cond=r.cond)
                for r in sub.itertuples()}
        cond_beta[v] = fl.condition_median_beta(fake)
    df_per["beta_cond_clamped"] = [cond_beta[r.variant].get(r.cond, np.nan)
                                   for r in df_per.itertuples()]
    df_per["beta_cond_raw_median"] = np.nan
    for v in VAR:
        sub = df_per[df_per.variant == v]
        for c in sub.cond.unique():
            m = np.nanmedian(sub[sub.cond == c].beta_raw.values)
            df_per.loc[(df_per.variant == v) & (df_per.cond == c),
                       "beta_cond_raw_median"] = m
    df_per["clamp_binds"] = ~np.isclose(df_per.beta_cond_raw_median,
                                        df_per.beta_cond_clamped, atol=1e-9)
    df_per["CVI"] = [fl.compute_CVI(fl.y_power, fl.TAU, beta=b)
                     if np.isfinite(b) else np.nan
                     for b in df_per.beta_cond_clamped]
    df_per["Delta"] = [fl.delta_powerlaw(b) if np.isfinite(b) else np.nan
                       for b in df_per.beta_cond_clamped]
    fl.save_csv(df_per, "e7_bearing_hi_variants.csv")

    print(f"\n  {'bearing':<12}{'variant':<18}{'n':>6}{'thr(g RMS)':>12}"
          f"{'beta_raw':>10}{'beta_cond':>10}{'clamped?':>10}{'CVI':>7}{'Delta':>8}")
    for r in df_per.itertuples():
        print(f"  {r.bearing:<12}{r.variant:<18}{r.n_cycles:>6}{r.threshold_rms:>12.3f}"
              f"{r.beta_raw:>10.3f}{r.beta_cond_clamped:>10.2f}"
              f"{('YES' if r.clamp_binds else 'no'):>10}{r.CVI:>7.2f}{r.Delta:>8.4f}")

    print("\n  per-condition clamped beta by variant:")
    for v in VAR:
        s = df_per[df_per.variant == v].drop_duplicates("cond").sort_values("cond")
        print(f"    {v:<18} " + "  ".join(
            f"c{r.cond}: beta={r.beta_cond_clamped:.2f} (raw med "
            f"{r.beta_cond_raw_median:.2f}) CVI={r.CVI:.2f}" for r in s.itertuples()))
    print("\n  raw per-bearing beta spread by variant:")
    for v in VAR:
        s = df_per[df_per.variant == v].beta_raw.values
        print(f"    {v:<18} min={np.nanmin(s):8.4f}  med={np.nanmedian(s):8.4f}  "
              f"max={np.nanmax(s):8.4f}")

    # -------------------------------------------------------------------
    fl.banner(f"E7.3b  bearing training ({ARCH}, epochs={EPOCHS_BEAR}, seeds={SEEDS}, "
              f"labels={BEAR_LABELS})\n  bearings={TRAIN_BEARINGS}  "
              f"variants={TRAIN_HI_VARIANTS}")
    rows = []
    t0 = time.time()
    for nm in TRAIN_BEARINGS:
        cond = bearings[nm]["cond"]
        for v in TRAIN_HI_VARIANTS:
            d = HI[nm][v]
            beta = float(cond_beta[v][cond])
            fns, grids = fl.standard_label_fns("power", tau_grid=TAU_G, beta=beta)
            ds = fl.build_dataset(d["hi"], fns, win=fl.BEARING_WIN, extra="bearing")
            yo, tt = ds["y_obs_te"], ds["tau_te"]
            diag = dict(n_test=len(yo), beta=beta,
                        CVI=fl.compute_CVI(fl.y_power, fl.TAU, beta=beta),
                        Delta=fl.delta_powerlaw(beta),
                        threshold_rms=d["thr"], n_cycles=d["n"],
                        frac_test_saturated=float(np.mean(yo <= 1e-9)),
                        y_obs_te_std=float(yo.std()),
                        rmse_label_const0=fl.rmse(np.zeros_like(yo), yo),
                        rmse_tau_constmean=fl.rmse(np.full_like(tt, tt.mean()), tt))
            for lab in BEAR_LABELS:
                for sd in SEEDS:
                    m = run_one(ds, grids, lab, sd, EPOCHS_BEAR)
                    rows.append(dict(bearing=nm, cond=cond, variant=v, label=lab,
                                     seed=sd, **diag, **m))
            print(f"  done {nm} {v:<18} beta={beta:.2f} n={d['n']:>5} "
                  f"n_test={diag['n_test']:>5} [{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    fl.save_csv(df, "e7_bearing_runs.csv")

    g = (df.groupby(["bearing", "cond", "variant", "label"])
           .agg(rmse_label=("rmse_label", "mean"),
                rmse_label_sd=("rmse_label", "std"),
                rmse_tau=("rmse_tau", "mean"),
                rmse_tau_sd=("rmse_tau", "std"),
                rmse_own=("rmse_own_target", "mean"),
                beta=("beta", "first"), CVI=("CVI", "first"),
                Delta=("Delta", "first"), n_test=("n_test", "first"),
                n_seeds=("seed", "count")).reset_index())
    fl.save_csv(g, "e7_bearing_summary.csv")

    fl.banner("E7.3c  fisher vs linear per HI construction (bearing)")
    imp = []
    for (nm, cond, v), sub in g.groupby(["bearing", "cond", "variant"]):
        d = sub.set_index("label")
        imp.append(dict(bearing=nm, cond=cond, variant=v,
                        beta=d["beta"].iloc[0], CVI=d["CVI"].iloc[0],
                        Delta=d["Delta"].iloc[0], n_test=int(d["n_test"].iloc[0]),
                        rmse_label_linear=d.loc["linear", "rmse_label"],
                        rmse_label_fisher=d.loc["fisher", "rmse_label"],
                        rmse_tau_linear=d.loc["linear", "rmse_tau"],
                        rmse_tau_fisher=d.loc["fisher", "rmse_tau"],
                        imp_label_pct=fl.improvement(d.loc["linear", "rmse_label"],
                                                     d.loc["fisher", "rmse_label"]),
                        imp_tau_pct=fl.improvement(d.loc["linear", "rmse_tau"],
                                                   d.loc["fisher", "rmse_tau"])))
    df_imp = pd.DataFrame(imp).sort_values(["bearing", "variant"])
    fl.save_csv(df_imp, "e7_bearing_improvements.csv")
    print(f"  {'bearing':<12}{'variant':<18}{'beta':>6}{'CVI':>6} "
          f"{'rmseL_lin':>10}{'rmseL_fis':>10}{'impL%':>8} "
          f"{'rmseT_lin':>10}{'rmseT_fis':>10}{'impT%':>8}")
    for r in df_imp.itertuples():
        print(f"  {r.bearing:<12}{r.variant:<18}{r.beta:>6.2f}{r.CVI:>6.2f} "
              f"{r.rmse_label_linear:>10.4f}{r.rmse_label_fisher:>10.4f}"
              f"{r.imp_label_pct:>+8.1f} "
              f"{r.rmse_tau_linear:>10.4f}{r.rmse_tau_fisher:>10.4f}"
              f"{r.imp_tau_pct:>+8.1f}")
    for v in TRAIN_HI_VARIANTS:
        s = df_imp[df_imp.variant == v]
        print(f"  variant {v:<18} mean imp: label {s.imp_label_pct.mean():+.1f}%  "
              f"tau {s.imp_tau_pct.mean():+.1f}%  "
              f"({(s.imp_tau_pct>0).sum()}/{len(s)} positive in tau)")
    print(f"\n  total bearing wall time {time.time()-t0:.0f}s")
    return df_per, df, g, df_imp


# ===========================================================================
# figure
# ===========================================================================
def stage_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = fl.RESULT_DIR
    bp = pd.read_csv(os.path.join(R, "e7_battery_threshold_params.csv"))
    bi = pd.read_csv(os.path.join(R, "e7_battery_improvements.csv"))
    hv = pd.read_csv(os.path.join(R, "e7_bearing_hi_variants.csv"))
    hi_imp = pd.read_csv(os.path.join(R, "e7_bearing_improvements.csv"))

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))

    # (a) B0005 SoH under different thresholds, arm A
    _, caps = fl.load_battery_capacity("B0005")
    cn = caps[0]
    for ef in THRESHOLDS:
        soh = np.clip((caps - ef * cn) / (cn - ef * cn + 1e-8), 0, 1)
        tau = np.linspace(0, 1, len(soh))
        ax[0, 0].plot(tau, soh, lw=1.4, label=f"eol_frac={ef:.2f}")
    ax[0, 0].axhline(0, color="k", lw=0.6)
    ax[0, 0].set_title("(a) B0005 SoH, ARM A (record-anchored)")
    ax[0, 0].set_xlabel(r"$\tau$ = cycle / record length")
    ax[0, 0].set_ylabel("SoH")
    ax[0, 0].axvspan(0.7, 1.0, color="grey", alpha=0.18)
    ax[0, 0].legend(fontsize=7)

    # (b) fitted b vs threshold
    for arm, mk in (("A_record", "o-"), ("B_threshold", "s--")):
        s = bp[(bp.arm == arm) & bp.b.notna()]
        for cell, ss in s.groupby("cell"):
            ss = ss.sort_values("eol_frac")
            ax[0, 1].plot(ss.eol_frac, ss.b, mk, ms=4, lw=1.1,
                          label=f"{cell} {arm.split('_')[0]}")
    ax[0, 1].axhline(1.0, color="k", ls=":", lw=0.8)
    ax[0, 1].set_title("(b) refitted stretched-exp. exponent $b$")
    ax[0, 1].set_xlabel("eol_frac")
    ax[0, 1].set_ylabel("$b$")
    ax[0, 1].legend(fontsize=6, ncol=2)

    # (c) improvement vs threshold, tau space
    for arm, mk in (("A_record", "o-"), ("B_threshold", "s--")):
        s = bi[bi.arm == arm]
        for cell, ss in s.groupby("cell"):
            ss = ss.sort_values("eol_frac")
            ax[0, 2].plot(ss.eol_frac, ss.imp_tau_pct, mk, ms=4, lw=1.1,
                          label=f"{cell} {arm.split('_')[0]}")
    ax[0, 2].axhline(0, color="k", lw=0.8)
    ax[0, 2].set_title(r"(c) fisher vs linear, label-invariant $\tau$ space")
    ax[0, 2].set_xlabel("eol_frac")
    ax[0, 2].set_ylabel("improvement [%]")
    ax[0, 2].legend(fontsize=6, ncol=2)

    # (d) HI constructions for Bearing1_1
    bset = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    V = hi_variants(bset["Bearing1_1"]["rms"])
    for v, d in V.items():
        ax[1, 0].plot(np.linspace(0, 1, d["n"]), d["hi"], lw=1.2, label=v)
    ax[1, 0].set_title("(d) Bearing1_1 health indicator, 5 constructions")
    ax[1, 0].set_xlabel(r"$\tau$")
    ax[1, 0].set_ylabel("HI")
    ax[1, 0].legend(fontsize=6)

    # (e) beta_raw per variant
    vs = list(dict.fromkeys(hv.variant))
    for i, v in enumerate(vs):
        s = hv[hv.variant == v]
        ax[1, 1].scatter(np.full(len(s), i) + np.linspace(-.16, .16, len(s)),
                         s.beta_raw, s=22)
    ax[1, 1].set_yscale("log")
    ax[1, 1].axhspan(1.5, 6.0, color="green", alpha=0.12)
    ax[1, 1].set_xticks(range(len(vs)))
    ax[1, 1].set_xticklabels([v[:12] for v in vs], rotation=35, ha="right", fontsize=6)
    ax[1, 1].set_title(r"(e) per-bearing raw $\beta$ (band = clamp [1.5,6])")
    ax[1, 1].set_ylabel(r"$\beta$")

    # (f) bearing improvement per variant
    w = 0.35
    bs = list(dict.fromkeys(hi_imp.bearing))
    for j, v in enumerate(dict.fromkeys(hi_imp.variant)):
        s = hi_imp[hi_imp.variant == v].set_index("bearing").reindex(bs)
        ax[1, 2].bar(np.arange(len(bs)) + (j - 1) * w / 1.2, s.imp_tau_pct,
                     width=w / 1.3, label=v)
    ax[1, 2].axhline(0, color="k", lw=0.8)
    ax[1, 2].set_xticks(range(len(bs)))
    ax[1, 2].set_xticklabels(bs, fontsize=7)
    ax[1, 2].set_title(r"(f) bearing fisher-vs-linear, $\tau$ space")
    ax[1, 2].set_ylabel("improvement [%]")
    ax[1, 2].legend(fontsize=6)

    fig.suptitle("E7 — sensitivity of the Fisher-optimal-label framework to the "
                 "failure-threshold criterion (R2-5)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(fl.FIG_DIR, "e7_threshold.pdf")
    fig.savefig(p)
    print("figure ->", p)


# ===========================================================================
# E7.4  mechanism / verdict
# ===========================================================================
R2_5_TEXT = [
    "Failure threshold criterion (new subsection).",
    "",
    "For every unit the framework needs a failure threshold z_thr and a healthy",
    "reference z_0, because these two numbers define both the health scale",
    "h = (z - z_thr)/(z_0 - z_thr) and the normalised time tau = i/N_thr, where",
    "N_thr is the first cycle at which the threshold is crossed. The boundary",
    "conditions g(0)=1 and g(1)=0 of Theorem 1 are statements about tau and are",
    "therefore only consistent with the measured health when tau=1 is the",
    "threshold-crossing instant, not merely the last available observation.",
    "",
    "Batteries (NASA PCoE). z is the discharge capacity, z_0 = C_nom is the capacity",
    "of the first discharge cycle of the record and z_thr = C_eol = 0.80 C_nom, the",
    "standard 80%-of-nominal end-of-life criterion. N_eol is the first cycle with",
    "C <= C_eol (cycle 100/60/123/74 for B0005/B0006/B0007/B0018) and the record is",
    "truncated there, so SoH(tau=1)=0 exactly. The stretched-exponential parameters",
    "(alpha_b, b) are refitted for each threshold, because changing C_eol changes both",
    "the vertical scale and the time scale of the normalised curve.",
    "",
    "Bearings (PRONOSTIA). The rig stops when the raw vibration amplitude exceeds 20 g,",
    "so the physical threshold is an amplitude limit. Because the RMS value reached at",
    "that instant is unit-dependent (1.79-7.80 g RMS here), we state explicitly which",
    "convention is used: the health indicator is normalised by the final value of the",
    "monotone Savitzky-Golay (window 21, order 3) RMS envelope of that same record, so",
    "the threshold is implicit and per-unit and HI(tau=1)=0 holds by construction.",
    "",
    "Threshold sensitivity (new appendix). We repeated the battery study for",
    "eol_frac in {0.70,0.75,0.80,0.85} under both anchoring conventions (4 cells x 4",
    "thresholds x {linear, Fisher, physics} x LSTM x 3 seeds, 270 runs) and the bearing",
    "study for five health-indicator constructions. Four facts must be reported.",
    "",
    "(i) Feasibility. At eol_frac = 0.70 cells B0007 and B0018 never reach the threshold",
    "within the available record (minimum SoH 0.135 and 0.076), so the threshold-anchored",
    "convention is undefined and the record-anchored convention violates g(1)=0. A",
    "threshold is only admissible for a unit if the record actually crosses it.",
    "",
    "(ii) The record-anchored convention manufactures the label-space gain. At",
    "eol_frac = 0.80 the end-of-life crossing occurs at cycle 100/60/123/74 of",
    "B0005/B0006/B0007/B0018, so 27-64% of each record lies beyond end of life and the",
    "clipped SoH is identically zero there. The 30% test window is then fully saturated in",
    "11 of the 16 (cell, threshold) combinations, and on those a model that outputs zero",
    "everywhere attains RMSE = 0.000 against the measured signal. Consistently, the",
    "reported advantage of the Fisher-optimal label grows monotonically with the",
    "threshold (B0005: +21.6% at 0.70, +54.6% at 0.75, +75.2% at 0.80, +82.1% at 0.85) and",
    "across all 30 configurations it correlates with the saturated fraction of the test",
    "window at r = +0.81 (p = 7e-08). In the label-invariant tau metric the same",
    "correlation reverses sign (r = -0.77, p = 7e-07) and the mean effect is -55.3%",
    "(1 of 16 configurations positive).",
    "",
    "(iii) Under the self-consistent threshold-anchored convention the saturation",
    "disappears (at most 20% of any test window), the refitted exponent is b = 0.90-2.32",
    "with alpha_b driven to its lower bound in 6 of 14 fits (the stretched exponential",
    "degenerating to the power law 1 - tau^b), CVI falls from 0.33-1.86 to 0.01-0.82 and the",
    "RMS separation between the Fisher and linear labels falls from 0.048-0.399 to",
    "0.002-0.165. The measured effect is then -15.1% in label space and -6.6% in tau space",
    "(5 of 14 configurations positive). The battery gains must therefore be presented as",
    "conditional on the record-anchored convention.",
    "",
    "(iv) Bearings. Because the PRONOSTIA health indicator carries no explicit threshold,",
    "the fitted Paris exponent is not identifiable from the data: over five defensible",
    "constructions of the same six records the per-bearing beta spans -0.02 to 111.0, and",
    "the clamp to [1.5, 6.0] is active in 28 of 30 cases, so the values 6.00/1.50/5.32 used",
    "in the paper are set by the clamp rather than by the fit. Two of the five",
    "constructions (unsmoothed envelope; explicit 3x-baseline alarm with truncation) put",
    "every operating condition at beta = 1.50, which removes the condition-dependent CVI",
    "ordering the paper uses to explain when the Fisher label helps. On Bearing1_1 the",
    "label-space gain is stable across the two implicit-threshold constructions (+75.3%,",
    "+75.7%) but drops to +20.7% under the explicit alarm threshold, and in tau space it",
    "falls from +44.7% and +35.8% to -6.5%.",
]


def stage_analysis():
    R = fl.RESULT_DIR
    bp = pd.read_csv(os.path.join(R, "e7_battery_threshold_params.csv"))
    bi = pd.read_csv(os.path.join(R, "e7_battery_improvements.csv"))
    bs = pd.read_csv(os.path.join(R, "e7_battery_summary.csv"))
    hv = pd.read_csv(os.path.join(R, "e7_bearing_hi_variants.csv"))
    hi = pd.read_csv(os.path.join(R, "e7_bearing_improvements.csv"))

    fl.banner("E7.4a  MECHANISM: does the threshold drive the label-space 'gain'?")
    from scipy import stats
    out = {}
    for arm in ("A_record", "B_threshold", "both"):
        s = bi if arm == "both" else bi[bi.arm == arm]
        pr = stats.pearsonr(s.frac_test_sat, s.imp_label_pct)
        sr = stats.spearmanr(s.frac_test_sat, s.imp_label_pct)
        out[arm] = dict(n=len(s), pearson_r=pr[0], pearson_p=pr[1],
                        spearman_rho=sr[0], spearman_p=sr[1])
        print(f"  {arm:<12} n={len(s):>2}  corr(frac_test_saturated, imp_label%)  "
              f"Pearson r={pr[0]:+.3f} (p={pr[1]:.2g})  "
              f"Spearman rho={sr[0]:+.3f} (p={sr[1]:.2g})")
    prt = stats.pearsonr(bi.frac_test_sat, bi.imp_tau_pct)
    print(f"  both         corr(frac_test_saturated, imp_TAU%)   "
          f"Pearson r={prt[0]:+.3f} (p={prt[1]:.2g})")
    out["tau_vs_saturation_pearson"] = dict(r=prt[0], p=prt[1])

    print("\n  degenerate-metric check (configs whose test window is 100% saturated):")
    deg = bs[(bs.frac_test_sat >= 0.999)].drop_duplicates(["cell", "eol_frac", "arm"])
    print(f"    {len(deg)} of {len(bs.drop_duplicates(['cell','eol_frac','arm']))} "
          f"(cell,threshold,arm) configs; on those the CONSTANT-ZERO predictor scores "
          f"rmse_label = {deg.rmse_label_const0.max():.2e} (perfect)")
    out["n_configs_test_fully_saturated"] = int(len(deg))
    out["n_configs_total"] = int(len(bs.drop_duplicates(['cell', 'eol_frac', 'arm'])))
    out["max_rmse_label_of_const_zero_on_saturated"] = float(deg.rmse_label_const0.max())

    print("\n  monotone trend of imp_label% with the threshold (ARM A):")
    for cell, s in bi[bi.arm == "A_record"].groupby("cell"):
        s = s.sort_values("eol_frac")
        print(f"    {cell}: " + "  ".join(f"{e:.2f}->{v:+.1f}%"
                                          for e, v in zip(s.eol_frac, s.imp_label_pct)))
    print("  ... and of imp_TAU% with the threshold (ARM A):")
    for cell, s in bi[bi.arm == "A_record"].groupby("cell"):
        s = s.sort_values("eol_frac")
        print(f"    {cell}: " + "  ".join(f"{e:.2f}->{v:+.1f}%"
                                          for e, v in zip(s.eol_frac, s.imp_tau_pct)))

    fl.banner("E7.4b  label geometry vs threshold (why the gain collapses under ARM B)")
    q = bp[bp.b.notna()]
    for arm, s in q.groupby("arm"):
        print(f"  {arm}: b in [{s.b.min():.3f}, {s.b.max():.3f}]  "
              f"CVI in [{s.CVI.min():.3f}, {s.CVI.max():.3f}]  "
              f"Delta in [{s.Delta.min():.5f}, {s.Delta.max():.5f}]  "
              f"|g*-g_lin|_rms in [{s.label_sep_fisher_vs_linear.min():.4f}, "
              f"{s.label_sep_fisher_vs_linear.max():.4f}]  "
              f"a_b at lower bound in {int(s.ab_at_lower_bound.sum())}/{len(s)} fits")
        out[f"geometry_{arm}"] = dict(
            b_min=float(s.b.min()), b_max=float(s.b.max()),
            CVI_min=float(s.CVI.min()), CVI_max=float(s.CVI.max()),
            Delta_min=float(s.Delta.min()), Delta_max=float(s.Delta.max()),
            sep_min=float(s.label_sep_fisher_vs_linear.min()),
            sep_max=float(s.label_sep_fisher_vs_linear.max()),
            n_ab_at_bound=int(s.ab_at_lower_bound.sum()), n_fits=int(len(s)))
    j = bi.merge(bp[["cell", "eol_frac", "arm", "CVI", "label_sep_fisher_vs_linear"]],
                 on=["cell", "eol_frac", "arm"], how="left")
    pr = stats.pearsonr(j.CVI.values, j.imp_label_pct.values)
    print(f"  corr(CVI, imp_label%) over all {len(j)} battery configs: r={pr[0]:+.3f} "
          f"(p={pr[1]:.2g})")
    out["cvi_vs_implabel_pearson"] = dict(r=pr[0], p=pr[1])
    fl.save_csv(j, "e7_battery_geometry_vs_error.csv")

    fl.banner("E7.4c  bearing: how much does the HI construction move beta?")
    piv = hv.pivot_table(index="bearing", columns="variant", values="beta_raw")
    print(piv.round(4).to_string())
    print("\n  per-condition CLAMPED beta actually used, by variant:")
    p2 = hv.drop_duplicates(["variant", "cond"]).pivot_table(
        index="cond", columns="variant", values="beta_cond_clamped")
    print(p2.round(2).to_string())
    print(f"\n  clamp binds in {int(hv.clamp_binds.sum())}/{len(hv)} "
          f"(bearing,variant) rows -> the beta the paper uses is set by the clamp, "
          f"not by the fit")
    out["beta_raw_range_over_variants"] = dict(
        min=float(np.nanmin(hv.beta_raw)), max=float(np.nanmax(hv.beta_raw)))
    out["clamp_binds"] = f"{int(hv.clamp_binds.sum())}/{len(hv)}"
    out["cond_beta_by_variant"] = {c: {v: float(p2.loc[c, v]) for v in p2.columns}
                                   for c in p2.index}

    print("\n  trained-variant improvements (3 bearings):")
    for v, s in hi.groupby("variant"):
        print(f"    {v:<18} label {s.imp_label_pct.mean():+6.1f}%   "
              f"tau {s.imp_tau_pct.mean():+6.1f}%   "
              f"tau positive {int((s.imp_tau_pct>0).sum())}/{len(s)}")
        out[f"bearing_{v}"] = dict(imp_label_mean=float(s.imp_label_pct.mean()),
                                  imp_tau_mean=float(s.imp_tau_pct.mean()),
                                  n_tau_positive=int((s.imp_tau_pct > 0).sum()),
                                  n=int(len(s)))

    fl.banner("E7.4d  structural check found while running E7 (explains a duplicate arm)")
    print("  Under homoscedastic noise sqrt(I) = |dy*/dtau|, so Theorem 1 gives")
    print("    g*(tau) = int_tau^1 |y*'| / int_0^1 |y*'| = (y*(tau)-y*(1))/(y*(0)-y*(1)) = y*(tau)")
    print("  i.e. the Fisher-optimal label IS the physics label whenever sigma is constant.")
    chk = []
    for kw in [dict(ab=12.30, b=2.857), dict(ab=1e-3, b=1.091), dict(ab=3.0, b=0.70)]:
        d = float(np.abs(fl.fisher_label(fl.y_battery, TAU_G, **kw)
                         - fl.y_battery(TAU_G, **kw)).max())
        chk.append(d)
        print(f"    battery ab={kw['ab']:.3g} b={kw['b']:.3f}: max|g*-y*| = {d:.2e}")
    for b in (1.50, 5.32, 6.00):
        d = float(np.abs(fl.fisher_label(fl.y_power, TAU_G, beta=b)
                         - fl.y_power(TAU_G, beta=b)).max())
        chk.append(d)
        print(f"    power   beta={b:.2f}: max|g*-y*| = {d:.2e}")
    dh = float(np.abs(fl.fisher_label(fl.y_power, TAU_G, beta=6.0,
                                      sigma2=lambda t: fl.sigma2_growing(t, 1.0, 4.0, 2.0))
                      - fl.y_power(TAU_G, beta=6.0)).max())
    print(f"    with sigma^2 = 1 + 4 tau^2 (beta=6) they DO differ: max|g*-y*| = {dh:.4f}")
    print("  => the 'physics' arm of the battery sweep duplicates the 'fisher' arm to 5")
    print("     decimals (verified in e7_battery_runs.csv); the two labels are only")
    print("     distinct under heteroscedastic noise.")
    out["fisher_equals_physics_max_abs_diff_const_noise"] = float(max(chk))
    out["fisher_vs_physics_max_abs_diff_hetero_noise"] = dh

    fl.banner("E7.4e  VERDICT + text for R2-5")
    for line in R2_5_TEXT:
        print("  " + line)

    summary = dict(
        experiment="E7", reviewer="R2-5",
        scope=dict(battery=dict(cells=fl.BATTERY_CELLS, thresholds=THRESHOLDS,
                                arms=["A_record", "B_threshold"], labels=BATT_LABELS,
                                arch=ARCH, seeds=SEEDS, epochs=EPOCHS_BATT,
                                n_runs=int(len(pd.read_csv(
                                    os.path.join(R, "e7_battery_runs.csv"))))),
                   bearing=dict(variants=list(dict.fromkeys(hv.variant)),
                                trained_variants=TRAIN_HI_VARIANTS,
                                trained_bearings=TRAIN_BEARINGS,
                                labels=BEAR_LABELS, arch=ARCH, seeds=SEEDS,
                                epochs=EPOCHS_BEAR,
                                n_runs=int(len(pd.read_csv(
                                    os.path.join(R, "e7_bearing_runs.csv")))))),
        battery_arm_means={arm: dict(
            imp_label_pct=float(s.imp_label_pct.mean()),
            imp_tau_pct=float(s.imp_tau_pct.mean()),
            n_tau_positive=int((s.imp_tau_pct > 0).sum()), n=int(len(s)))
            for arm, s in bi.groupby("arm")},
        mechanism=out, r2_5_text=R2_5_TEXT, definitions=DEFINITIONS)
    p = fl.save_json(summary, "e7_summary.json")
    print("\n  summary ->", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "defs", "battery", "bearing", "fig", "analysis"])
    a = ap.parse_args()
    if a.stage in ("all", "defs"):
        print_definitions()
        fl.save_json(DEFINITIONS, "e7_definitions.json")
    if a.stage in ("all", "battery"):
        stage_battery()
    if a.stage in ("all", "bearing"):
        stage_bearing()
    if a.stage in ("all", "fig"):
        stage_fig()
    if a.stage in ("all", "analysis"):
        stage_analysis()


if __name__ == "__main__":
    main()
