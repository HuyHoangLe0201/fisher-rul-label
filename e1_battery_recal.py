"""
E1 -- NASA battery re-calibration and full battery re-run.

Reviewer comments addressed
---------------------------
R1-2  state the label definitions / formulas per dataset  -> section E1.0
R2-6  justify the stretched-exponential model              -> sections E1.1 / E1.2
FINDING B repair: the submitted (alpha_b, b) are hard-coded, not fitted.

Arms
----
A  'submitted' : alpha_b, b = fl.CELL_KW_SUBMITTED  (reproduction of the paper)
B  'fitted'    : alpha_b, b = least squares on the measured SoH (correction)
C  'eol_trunc' : *bonus diagnostic*. Record truncated at the true EoL crossing so
                 that tau = 1 coincides with end of life and the SoH signal is NOT
                 saturated at zero over the test window; parameters re-fitted on
                 the truncated record.  3 seeds only (budget).

Everything is reported under BOTH metrics: rmse_label (what the submitted paper
reports: prediction vs measured signal) and rmse_tau (label-invariant).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fisher_lab as fl

T_START = time.time()
TAU_G = fl.TAU_FINE
LABELS = ["linear", "pwlinear", "fisher", "physics"]
ARCHS = ["lstm", "cnn"]
EPOCHS = 80
RMAX = 0.8
PW_VARIANT = "paper"
SEEDS_MAIN = list(fl.SEEDS)          # 5 seeds for arms A and B (as specified)
SEEDS_C = list(fl.SEEDS[:3])         # 3 seeds for the bonus arm C (budget)


def elapsed():
    return f"[t+{time.time() - T_START:6.1f}s]"


# ============================================================================
# E1.0  label definitions actually used (R1-2)
# ============================================================================
LABEL_DEFS = {
    "signal": ("NASA AMES battery: per-cycle discharge capacity C_k -> "
               "SoH_k = clip((C_k - 0.8*C_0) / (C_0 - 0.8*C_0), 0, 1); "
               "tau_k = k / (N-1) over ALL recorded discharge cycles."),
    "features": ("sliding window of 30 cycles, 4 channels "
                 "[SoH, dSoH, normalised cumulative |dSoH|, tau]; "
                 "70/30 chronological split."),
    "linear": "g_lin(tau) = 1 - tau",
    "pwlinear": f"g_pw(tau) = min(Rmax, 1 - tau), Rmax = {RMAX} (variant '{PW_VARIANT}')",
    "physics": ("g_phys(tau) = y*(tau; alpha_b, b) = "
                "(exp(-alpha_b tau^b) - exp(-alpha_b)) / (1 - exp(-alpha_b))"),
    "fisher": ("g*(tau) = int_tau^1 sqrt(I(u)) du / int_0^1 sqrt(I(u)) du, "
               "I(tau) = (dy*/dtau)^2 / sigma^2(tau), sigma^2 = const (as submitted)"),
}

fl.banner("E1.0  label definitions used on the battery dataset (R1-2)")
for k, v in LABEL_DEFS.items():
    print(f"  {k:<9}: {v}")


# ============================================================================
# E1.1  submitted vs fitted (alpha_b, b)
# ============================================================================
def gof(soh, ab, b):
    """R2 / SSE of y_battery(.;ab,b) against the measured SoH."""
    soh = np.asarray(soh, float)
    tau = np.linspace(0.0, 1.0, len(soh))
    pred = fl.y_battery(tau, ab, b)
    sse = float(np.sum((soh - pred) ** 2))
    tot = float(np.sum((soh - soh.mean()) ** 2)) + 1e-12
    return dict(sse=sse, r2=1.0 - sse / tot, rmse=float(np.sqrt(sse / len(soh))))


def delta_batt(ab, b, tau=TAU_G):
    """Misspecification gap Delta = int_0^1 (y_lin - y*)^2 dtau (Proposition 2)."""
    return float(np.trapezoid((fl.y_linear(tau) - fl.y_battery(tau, ab, b)) ** 2, tau))


def shape_of(b):
    return "concave (diffusion-limited, early knee)" if b < 1.0 else \
           "convex (late knee)" if b > 1.0 else "pure exponential"


fl.banner("E1.1  NASA cells: submitted hard-coded vs least-squares fitted (alpha_b, b)")
CELLS = {}
par_rows = []
for cell in fl.BATTERY_CELLS:
    soh, caps = fl.load_battery_capacity(cell)
    sub = dict(fl.CELL_KW_SUBMITTED[cell])
    fit = fl.fit_battery_params(soh)
    fit_kw = dict(ab=fit["ab"], b=fit["b"])

    g_sub, g_fit = gof(soh, **sub), gof(soh, **fit_kw)
    cvi_sub = fl.compute_CVI(fl.y_battery, fl.TAU, **sub)
    cvi_fit = fl.compute_CVI(fl.y_battery, fl.TAU, **fit_kw)
    d_sub, d_fit = delta_batt(**sub), delta_batt(**fit_kw)

    CELLS[cell] = dict(soh=soh, caps=caps, sub=sub, fit=fit_kw)
    par_rows.append(dict(
        cell=cell, n_cycles=len(soh),
        ab_sub=sub["ab"], b_sub=sub["b"], r2_sub=g_sub["r2"], sse_sub=g_sub["sse"],
        cvi_sub=cvi_sub, delta_sub=d_sub, shape_sub=shape_of(sub["b"]),
        ab_fit=fit_kw["ab"], b_fit=fit_kw["b"], r2_fit=g_fit["r2"], sse_fit=g_fit["sse"],
        cvi_fit=cvi_fit, delta_fit=d_fit, shape_fit=shape_of(fit_kw["b"]),
    ))
    print(f"  {cell}  n={len(soh)}")
    print(f"    submitted  ab={sub['ab']:5.2f}  b={sub['b']:5.3f}  R2={g_sub['r2']:+.4f}  "
          f"SSE={g_sub['sse']:7.3f}  CVI={cvi_sub:5.2f}  Delta={d_sub:.4f}  {shape_of(sub['b'])}")
    print(f"    fitted     ab={fit_kw['ab']:5.2f}  b={fit_kw['b']:5.3f}  R2={g_fit['r2']:+.4f}  "
          f"SSE={g_fit['sse']:7.3f}  CVI={cvi_fit:5.2f}  Delta={d_fit:.4f}  {shape_of(fit_kw['b'])}")

df_par = pd.DataFrame(par_rows)
fl.save_csv(df_par, "e1_battery_params_submitted_vs_fitted.csv")
print(f"\n  CVI range  submitted [{df_par.cvi_sub.min():.2f}, {df_par.cvi_sub.max():.2f}]"
      f"   (paper prints [4.65, 7.82])")
print(f"  CVI range  fitted    [{df_par.cvi_fit.min():.2f}, {df_par.cvi_fit.max():.2f}]")
print(f"  b range    submitted [{df_par.b_sub.min():.2f}, {df_par.b_sub.max():.2f}]  "
      f"-> inside the paper's stated physical range b in [0.5, 1.0]")
print(f"  b range    fitted    [{df_par.b_fit.min():.2f}, {df_par.b_fit.max():.2f}]  "
      f"-> OUTSIDE b in [0.5, 1.0]; Proposition 2(i) assumes b < 1 and no longer applies")
print(f"  Delta      submitted [{df_par.delta_sub.min():.4f}, {df_par.delta_sub.max():.4f}]  "
      f"(paper Table 'battery gap' quotes 0.1116-0.1487)")
print(f"  Delta      fitted    [{df_par.delta_fit.min():.4f}, {df_par.delta_fit.max():.4f}]")


# ============================================================================
# E1.2  saturation diagnostic -- is rmse_label meaningful on these cells?
# ============================================================================
fl.banner("E1.2  test-window diagnostic: does the battery evaluation target carry signal?")
sat_rows = []
for cell in fl.BATTERY_CELLS:
    c = CELLS[cell]
    soh, caps = c["soh"], c["caps"]
    fns, grids = fl.standard_label_fns("battery", tau_grid=TAU_G, rmax=RMAX,
                                       pw_variant=PW_VARIANT, **c["sub"])
    ds = fl.build_dataset(soh, fns, win=fl.BATTERY_WIN, extra="battery")
    yo = ds["y_obs_te"]
    tau = np.linspace(0.0, 1.0, len(soh))
    sat = soh <= 1e-9
    tau_sat = float(tau[np.argmax(sat)]) if sat.any() else float("nan")
    # trivial baselines
    rmse_label_zero = fl.rmse(np.zeros_like(yo), yo)          # constant-0 predictor
    rmse_tau_const = fl.rmse(np.full_like(ds["tau_te"], ds["tau_te"].mean()), ds["tau_te"])
    row = dict(cell=cell, n_cycles=len(soh), frac_soh_saturated=float(sat.mean()),
               tau_first_saturated=tau_sat, n_test=len(yo),
               tau_test_lo=float(ds["tau_te"].min()), tau_test_hi=float(ds["tau_te"].max()),
               y_obs_te_max=float(yo.max()), y_obs_te_std=float(yo.std()),
               frac_test_saturated=float(np.mean(yo <= 1e-9)),
               rmse_label_of_constant_zero=rmse_label_zero,
               rmse_tau_of_constant_tau=rmse_tau_const,
               rms_linear_target_te=float(np.sqrt(np.mean(ds["linear_te"] ** 2))),
               rms_fisher_target_te=float(np.sqrt(np.mean(ds["fisher_te"] ** 2))))
    sat_rows.append(row)
    print(f"  {cell}: SoH hits 0 at tau={tau_sat:.3f} ({100*sat.mean():.1f}% of record). "
          f"Test window tau=[{row['tau_test_lo']:.3f},{row['tau_test_hi']:.3f}], "
          f"n={row['n_test']}, y_obs_te max={row['y_obs_te_max']:.3g}, "
          f"std={row['y_obs_te_std']:.3g}, {100*row['frac_test_saturated']:.0f}% exactly zero")
    print(f"      -> rmse_label of the CONSTANT-ZERO predictor = {rmse_label_zero:.4f} "
          f"(perfect score, no learning)")
    print(f"      -> rms of own target on test: linear {row['rms_linear_target_te']:.4f} "
          f"vs fisher {row['rms_fisher_target_te']:.4f} "
          f"(ratio {row['rms_linear_target_te']/max(row['rms_fisher_target_te'],1e-12):.1f}x)")
    print(f"      -> rmse_tau of a constant-tau predictor = {rmse_tau_const:.4f}")
df_sat = pd.DataFrame(sat_rows)
fl.save_csv(df_sat, "e1_battery_saturation_diagnostic.csv")
print("\n  FINDING E: on ALL four cells the measured SoH is identically 0 over the whole")
print("  30% test window, so rmse_label degenerates to sqrt(mean(pred^2)) -- the RMS")
print("  magnitude of the prediction. The metric is minimised by predicting 0 everywhere.")


# ---------------------------------------------------------------------------
# E1.2b  ORACLE baseline: rmse_label of a model that reproduces its own label
#        exactly. No learning at all -- pure label geometry.
#        Run alone with:  python e1_battery_recal.py --oracle-only
# ---------------------------------------------------------------------------
fl.banner("E1.2b  ORACLE rmse_label (zero learning): label evaluated against y_obs_te")
orc_rows = []
for arm in ("submitted", "fitted"):
    for cell in fl.BATTERY_CELLS:
        c = CELLS[cell]
        kw = c["sub"] if arm == "submitted" else c["fit"]
        fns, grids = fl.standard_label_fns("battery", tau_grid=TAU_G, rmax=RMAX,
                                           pw_variant=PW_VARIANT, **kw)
        ds = fl.build_dataset(c["soh"], fns, win=fl.BATTERY_WIN, extra="battery")
        o = {lab: fl.rmse(ds[f"{lab}_te"], ds["y_obs_te"]) for lab in LABELS}
        orc_rows.append(dict(arm=arm, cell=cell, **{f"oracle_{k}": v for k, v in o.items()},
                             oracle_improv_pct=fl.improvement(o["linear"], o["fisher"])))
        print(f"  {arm:<10} {cell}: linear {o['linear']:.4f}  pwlin {o['pwlinear']:.4f}  "
              f"fisher {o['fisher']:.4f}  physics {o['physics']:.4f}  "
              f"-> 'improvement' {fl.improvement(o['linear'], o['fisher']):+.1f}% "
              f"with NO model at all")
df_orc = pd.DataFrame(orc_rows)
fl.save_csv(df_orc, "e1_battery_oracle_baseline.csv")
print("\n  Interpretation: because y_obs_te == 0 identically, the paper's battery")
print("  'improvement' is (rms of linear label on test) vs (rms of Fisher label on test).")
print("  It is a property of the two labels, reachable without training anything.")

if "--oracle-only" in sys.argv:
    fl.save_json(dict(experiment="E1", section="E1.2b oracle / saturation diagnostic",
                      label_definitions=LABEL_DEFS,
                      params=df_par.to_dict(orient="records"),
                      saturation=df_sat.to_dict(orient="records"),
                      oracle=df_orc.to_dict(orient="records")),
                 "e1_battery_oracle_summary.json")
    print("\n  --oracle-only: stopping before the training sweeps.")
    sys.exit(0)


# ============================================================================
# E1.3 / E1.4  the training sweeps
# ============================================================================
def make_arm(cell, kind):
    """Return (signal, label_fns, grids, phys_kw, tag) for one arm of one cell."""
    c = CELLS[cell]
    if kind in ("submitted", "fitted"):
        soh = c["soh"]
        kw = c["sub"] if kind == "submitted" else c["fit"]
    elif kind == "eol_trunc":
        caps = c["caps"]
        c_eol = 0.80 * caps[0]
        below = np.where(caps <= c_eol)[0]
        k = int(below[0]) if below.size else len(caps) - 1
        caps_t = caps[: k + 1]
        soh = np.clip((caps_t - c_eol) / (caps[0] - c_eol + 1e-8), 0.0, 1.0)
        kw = {kk: vv for kk, vv in fl.fit_battery_params(soh).items() if kk in ("ab", "b")}
    else:
        raise ValueError(kind)
    fns, grids = fl.standard_label_fns("battery", tau_grid=TAU_G, rmax=RMAX,
                                       pw_variant=PW_VARIANT, **kw)
    ds = fl.build_dataset(soh, fns, win=fl.BATTERY_WIN, extra="battery")
    return soh, ds, grids, kw


def run_one(ds, grids, label, arch, seed):
    net = fl.train_net(ds["Xtr"], ds[f"{label}_tr"], arch=arch, seed=seed,
                       epochs=EPOCHS, threads=2)
    m = fl.evaluate(net, ds, label, grids, tau_grid=TAU_G)
    return dict(rmse_label=m["rmse_label"], rmse_tau=m["rmse_tau"],
                rmse_own_target=m["rmse_own_target"], mae_tau=m["mae_tau"],
                rmse_rul=m["rmse_rul"], pred_rms=float(np.sqrt(np.mean(m["pred"] ** 2))),
                pred_mean=float(np.mean(m["pred"])))


runs = []

fl.banner("E1.3  arms A ('submitted') and B ('fitted'): 4 cells x 4 labels x 2 archs x 5 seeds")
print("  NOTE: the 'linear' and 'pwlinear' labels do not depend on (alpha_b, b) and the")
print("  input signal is the same, so those runs are EXACTLY identical between arm A and")
print("  arm B. They are trained once and recorded under both arms (no approximation).")
for cell in fl.BATTERY_CELLS:
    _, ds_sub, grids_sub, kw_sub = make_arm(cell, "submitted")
    _, ds_fit, grids_fit, kw_fit = make_arm(cell, "fitted")
    assert np.allclose(ds_sub["linear_tr"], ds_fit["linear_tr"])
    assert np.allclose(ds_sub["y_obs_te"], ds_fit["y_obs_te"])
    print(f"  {elapsed()} {cell}: ntr={len(ds_sub['Xtr'])} nte={len(ds_sub['Xte'])} "
          f"sub={kw_sub} fit={{'ab': {kw_fit['ab']:.3f}, 'b': {kw_fit['b']:.3f}}}")
    for arch in ARCHS:
        for seed in SEEDS_MAIN:
            for label in ("linear", "pwlinear"):
                r = run_one(ds_sub, grids_sub, label, arch, seed)
                for arm in ("submitted", "fitted"):
                    runs.append(dict(arm=arm, cell=cell, label=label, arch=arch,
                                     seed=seed, shared=True, **r))
            for arm, ds, grids in (("submitted", ds_sub, grids_sub),
                                   ("fitted", ds_fit, grids_fit)):
                for label in ("fisher", "physics"):
                    r = run_one(ds, grids, label, arch, seed)
                    runs.append(dict(arm=arm, cell=cell, label=label, arch=arch,
                                     seed=seed, shared=False, **r))
        print(f"    {elapsed()} {cell} {arch} done", flush=True)

fl.banner("E1.4  arm C (bonus): EoL-truncated record, parameters re-fitted, 3 seeds")
trunc_rows = []
for cell in fl.BATTERY_CELLS:
    soh_t, ds_t, grids_t, kw_t = make_arm(cell, "eol_trunc")
    cvi_t = fl.compute_CVI(fl.y_battery, fl.TAU, **kw_t)
    gt = gof(soh_t, **kw_t)
    trunc_rows.append(dict(cell=cell, n_cycles_trunc=len(soh_t),
                           ab=kw_t["ab"], b=kw_t["b"], r2=gt["r2"], sse=gt["sse"],
                           cvi=cvi_t, delta=delta_batt(**kw_t), shape=shape_of(kw_t["b"]),
                           n_tr=len(ds_t["Xtr"]), n_te=len(ds_t["Xte"]),
                           y_obs_te_std=float(ds_t["y_obs_te"].std()),
                           frac_test_saturated=float(np.mean(ds_t["y_obs_te"] <= 1e-9)),
                           rmse_label_of_constant_zero=fl.rmse(
                               np.zeros_like(ds_t["y_obs_te"]), ds_t["y_obs_te"]),
                           rmse_tau_of_constant_tau=fl.rmse(
                               np.full_like(ds_t["tau_te"], ds_t["tau_te"].mean()),
                               ds_t["tau_te"])))
    print(f"  {elapsed()} {cell}: n_trunc={len(soh_t)} ntr={len(ds_t['Xtr'])} "
          f"nte={len(ds_t['Xte'])} ab={kw_t['ab']:.3f} b={kw_t['b']:.3f} R2={gt['r2']:+.4f} "
          f"CVI={cvi_t:.2f} y_obs_te std={ds_t['y_obs_te'].std():.4f} "
          f"frac0={np.mean(ds_t['y_obs_te'] <= 1e-9):.2f}")
    for arch in ARCHS:
        for seed in SEEDS_C:
            for label in LABELS:
                r = run_one(ds_t, grids_t, label, arch, seed)
                runs.append(dict(arm="eol_trunc", cell=cell, label=label, arch=arch,
                                 seed=seed, shared=False, **r))
        print(f"    {elapsed()} {cell} {arch} done", flush=True)

df_trunc = pd.DataFrame(trunc_rows)
fl.save_csv(df_trunc, "e1_battery_eoltrunc_params.csv")

df_runs = pd.DataFrame(runs)
fl.save_csv(df_runs, "e1_battery_runs_all.csv")
print(f"\n  {elapsed()} total training runs recorded: {len(df_runs)} "
      f"(unique trainings: {len(df_runs[~df_runs.shared]) + len(df_runs[df_runs.shared]) // 2})")


# ============================================================================
# E1.5  aggregation -> replacement rows for the paper's Table 3 battery block
# ============================================================================
def agg(arm, metric):
    """mean/std over pooled (arch x seed) runs, per cell x label, as the paper does."""
    d = df_runs[df_runs.arm == arm]
    g = d.groupby(["cell", "label"])[metric].agg(["mean", "std", "count"])
    return g


def table_block(arm, metric, cvi_col):
    rows = []
    d = df_runs[df_runs.arm == arm]
    for cell in fl.BATTERY_CELLS:
        sub = d[d.cell == cell]
        piv = {lab: sub[sub.label == lab] for lab in LABELS}
        m = {lab: piv[lab][metric].mean() for lab in LABELS}
        s = {lab: piv[lab][metric].std(ddof=1) for lab in LABELS}
        # paired per-(arch,seed) improvement of fisher over linear
        key = ["arch", "seed"]
        lin = piv["linear"].set_index(key)[metric]
        fis = piv["fisher"].set_index(key)[metric]
        common = lin.index.intersection(fis.index)
        paired = (lin.loc[common] - fis.loc[common]) / lin.loc[common] * 100.0
        rows.append(dict(
            arm=arm, metric=metric, cell=cell, CVI=cvi_col[cell], n_runs=len(lin),
            linear_mean=m["linear"], linear_std=s["linear"],
            pwlin_mean=m["pwlinear"], pwlin_std=s["pwlinear"],
            fisher_mean=m["fisher"], fisher_std=s["fisher"],
            physics_mean=m["physics"], physics_std=s["physics"],
            improv_of_means_pct=fl.improvement(m["linear"], m["fisher"]),
            improv_paired_mean_pct=float(paired.mean()),
            improv_paired_std_pct=float(paired.std(ddof=1)),
            pwlin_vs_linear_pct=fl.improvement(m["linear"], m["pwlinear"]),
            physics_vs_fisher_pct=fl.improvement(m["fisher"], m["physics"]),
        ))
    return rows


cvi_sub = {r["cell"]: r["cvi_sub"] for r in par_rows}
cvi_fit = {r["cell"]: r["cvi_fit"] for r in par_rows}
cvi_trunc = {r["cell"]: r["cvi"] for r in trunc_rows}
CVI_BY_ARM = dict(submitted=cvi_sub, fitted=cvi_fit, eol_trunc=cvi_trunc)

tab_rows = []
for arm in ("submitted", "fitted", "eol_trunc"):
    for metric in ("rmse_label", "rmse_tau"):
        tab_rows += table_block(arm, metric, CVI_BY_ARM[arm])
df_tab = pd.DataFrame(tab_rows)
fl.save_csv(df_tab, "e1_battery_table3_replacement.csv")

PAPER = {"B0006": dict(cvi=4.65, lin=0.321, lins=0.029, pw=0.323, pws=0.028,
                       fis=0.087, fiss=0.035, imp=73.0),
         "B0005": dict(cvi=5.69, lin=0.358, lins=0.018, pw=0.366, pws=0.018,
                       fis=0.111, fiss=0.046, imp=68.9),
         "B0007": dict(cvi=6.15, lin=0.284, lins=0.025, pw=0.293, pws=0.027,
                       fis=0.102, fiss=0.055, imp=64.0),
         "B0018": dict(cvi=7.82, lin=0.345, lins=0.032, pw=0.345, pws=0.032,
                       fis=0.102, fiss=0.033, imp=70.4)}

fl.banner("E1.5  Table 3 battery block -- as submitted vs as re-computed")
print("  submitted paper rows (for reference):")
print(f"  {'cell':<7}{'CVI':>6} {'Linear':>16} {'PW-Lin':>16} {'Fisher':>16} {'Improv':>9}")
for cell in ("B0006", "B0005", "B0007", "B0018"):
    p = PAPER[cell]
    print(f"  {cell:<7}{p['cvi']:6.2f} {p['lin']:.3f}+-{p['lins']:.3f}    "
          f"{p['pw']:.3f}+-{p['pws']:.3f}    {p['fis']:.3f}+-{p['fiss']:.3f}    "
          f"{p['imp']:+6.1f}%")

for arm in ("submitted", "fitted", "eol_trunc"):
    for metric in ("rmse_label", "rmse_tau"):
        print(f"\n  ARM = {arm:<10} METRIC = {metric}")
        print(f"  {'cell':<7}{'CVI':>6} {'Linear':>16} {'PW-Lin':>16} {'Fisher':>16} "
              f"{'Physics':>16} {'Improv(means)':>14} {'Improv(paired)':>18}")
        d = df_tab[(df_tab.arm == arm) & (df_tab.metric == metric)]
        for _, r in d.iterrows():
            print(f"  {r.cell:<7}{r.CVI:6.2f} "
                  f"{r.linear_mean:.4f}+-{r.linear_std:.4f}  "
                  f"{r.pwlin_mean:.4f}+-{r.pwlin_std:.4f}  "
                  f"{r.fisher_mean:.4f}+-{r.fisher_std:.4f}  "
                  f"{r.physics_mean:.4f}+-{r.physics_std:.4f}  "
                  f"{r.improv_of_means_pct:+9.1f}%    "
                  f"{r.improv_paired_mean_pct:+7.1f}+-{r.improv_paired_std_pct:.1f}%")
        print(f"    improvement range (of means): "
              f"[{d.improv_of_means_pct.min():+.1f}%, {d.improv_of_means_pct.max():+.1f}%]")
        print(f"    PW-lin vs linear: "
              f"[{d.pwlin_vs_linear_pct.min():+.1f}%, {d.pwlin_vs_linear_pct.max():+.1f}%]")
        print(f"    physics vs fisher (Corollary 1 check): "
              f"[{d.physics_vs_fisher_pct.min():+.1f}%, {d.physics_vs_fisher_pct.max():+.1f}%]")

# per-architecture breakdown (the paper claims 70-82% CNN, 49-71% LSTM)
fl.banner("E1.6  per-architecture improvement of fisher over linear")
arch_rows = []
for arm in ("submitted", "fitted", "eol_trunc"):
    for metric in ("rmse_label", "rmse_tau"):
        for arch in ARCHS:
            d = df_runs[(df_runs.arm == arm) & (df_runs.arch == arch)]
            for cell in fl.BATTERY_CELLS:
                dd = d[d.cell == cell]
                ml = dd[dd.label == "linear"][metric].mean()
                mf = dd[dd.label == "fisher"][metric].mean()
                arch_rows.append(dict(arm=arm, metric=metric, arch=arch, cell=cell,
                                      linear=ml, fisher=mf,
                                      improv_pct=fl.improvement(ml, mf)))
df_arch = pd.DataFrame(arch_rows)
fl.save_csv(df_arch, "e1_battery_by_arch.csv")
for arm in ("submitted", "fitted", "eol_trunc"):
    for metric in ("rmse_label", "rmse_tau"):
        for arch in ARCHS:
            d = df_arch[(df_arch.arm == arm) & (df_arch.metric == metric)
                        & (df_arch.arch == arch)]
            print(f"  {arm:<10} {metric:<10} {arch:<5} improvement range "
                  f"[{d.improv_pct.min():+7.1f}%, {d.improv_pct.max():+7.1f}%]")


# ============================================================================
# E1.7  figure: measured SoH vs submitted-parameter curve vs fitted curve
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), sharex=True, sharey=True)
for ax, cell in zip(axes.ravel(), fl.BATTERY_CELLS):
    c = CELLS[cell]
    soh = c["soh"]
    tau = np.linspace(0.0, 1.0, len(soh))
    r = df_par[df_par.cell == cell].iloc[0]
    ax.plot(tau, soh, "o", ms=2.6, color="0.35", alpha=0.75, label="measured SoH")
    ax.plot(TAU_G, fl.y_battery(TAU_G, **c["sub"]), "--", lw=1.8, color="#c1272d",
            label=(f"submitted $\\alpha_b$={c['sub']['ab']:.2f}, $b$={c['sub']['b']:.2f}"
                   f"\n$R^2$={r.r2_sub:+.3f}, CVI={r.cvi_sub:.2f}"))
    ax.plot(TAU_G, fl.y_battery(TAU_G, **c["fit"]), "-", lw=1.8, color="#0b6e9e",
            label=(f"fitted $\\alpha_b$={c['fit']['ab']:.2f}, $b$={c['fit']['b']:.2f}"
                   f"\n$R^2$={r.r2_fit:+.3f}, CVI={r.cvi_fit:.2f}"))
    ts = df_sat[df_sat.cell == cell].iloc[0].tau_first_saturated
    if np.isfinite(ts):
        ax.axvline(ts, color="0.6", ls=":", lw=1.1)
        ax.text(ts, 1.03, "SoH$=$0", fontsize=6.5, color="0.4", ha="center")
    ax.axvspan(0.70, 1.0, color="#ffd9a0", alpha=0.45, zorder=0)
    ax.set_title(cell, fontsize=10)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=6.0, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5)
for ax in axes[1]:
    ax.set_xlabel(r"normalised time $\tau$")
for ax in axes[:, 0]:
    ax.set_ylabel("SoH  (1 = nominal, 0 = EoL)")
fig.suptitle("NASA cells: measured SoH vs submitted hard-coded and least-squares fitted "
             "stretched-exponential\n(shaded band = 30% test window)", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
figp = f"{fl.FIG_DIR}\\e1_battery_soh_submitted_vs_fitted.pdf"
fig.savefig(figp, bbox_inches="tight")
plt.close(fig)
print(f"\n  figure -> {figp}")


# ============================================================================
# E1.8  verdict
# ============================================================================
fl.banner("E1.8  do the paper's battery claims survive re-calibration?")


def rng(arm, metric, col="improv_of_means_pct"):
    d = df_tab[(df_tab.arm == arm) & (df_tab.metric == metric)]
    return float(d[col].min()), float(d[col].max())


verdict = {}
verdict["claim_CVI_4.65_7.82"] = dict(
    status="FAILS",
    submitted=[float(df_par.cvi_sub.min()), float(df_par.cvi_sub.max())],
    fitted=[float(df_par.cvi_fit.min()), float(df_par.cvi_fit.max())],
    eol_trunc=[float(df_trunc.cvi.min()), float(df_trunc.cvi.max())],
    note="the 4.65-7.82 range comes from hard-coded parameters with R2 = 0.45-0.84; "
         "least-squares fits (R2 = 0.94-0.99) give a much smaller CVI")
verdict["claim_improvement_64_73pct"] = dict(
    rmse_label_submitted=rng("submitted", "rmse_label"),
    rmse_label_fitted=rng("fitted", "rmse_label"),
    rmse_label_eol_trunc=rng("eol_trunc", "rmse_label"),
    rmse_tau_submitted=rng("submitted", "rmse_tau"),
    rmse_tau_fitted=rng("fitted", "rmse_tau"),
    rmse_tau_eol_trunc=rng("eol_trunc", "rmse_tau"))
verdict["claim_Regime3_CVI_gt_1"] = dict(
    submitted="holds (all CVI > 1)",
    fitted=("holds but marginally: CVI = "
            f"{df_par.cvi_fit.min():.2f}-{df_par.cvi_fit.max():.2f}, "
            "just above the Regime 2/3 boundary at 1.0, not deep in Regime 3"),
    eol_trunc=f"CVI = {df_trunc.cvi.min():.2f}-{df_trunc.cvi.max():.2f}")
verdict["claim_b_in_0.5_1.0"] = dict(
    status="FAILS",
    fitted_b=[float(df_par.b_fit.min()), float(df_par.b_fit.max())],
    trunc_b=[float(df_trunc.b.min()), float(df_trunc.b.max())],
    note="fitted b > 1 on every cell, i.e. convex / late-knee, the opposite of the "
         "concave diffusion-limited shape assumed in the text and in Proposition 2(i)")
verdict["FINDING_E_saturated_test_window"] = dict(
    status="CRITICAL",
    detail=("measured SoH is exactly 0 over 100% of the test window on all four cells "
            "(arms A and B), so rmse_label reduces to the RMS magnitude of the "
            "prediction and is minimised (=0) by a constant-zero predictor"),
    frac_test_saturated=[float(x) for x in df_sat.frac_test_saturated],
    rmse_label_of_constant_zero=[float(x) for x in df_sat.rmse_label_of_constant_zero])

for k, v in verdict.items():
    print(f"\n  {k}")
    for kk, vv in v.items():
        print(f"      {kk}: {vv}")

summary = dict(
    experiment="E1", epochs=EPOCHS, seeds_main=SEEDS_MAIN, seeds_arm_C=SEEDS_C,
    archs=ARCHS, labels=LABELS, win=fl.BATTERY_WIN, rmax=RMAX, pw_variant=PW_VARIANT,
    label_definitions=LABEL_DEFS,
    params=df_par.to_dict(orient="records"),
    saturation=df_sat.to_dict(orient="records"),
    eol_trunc_params=df_trunc.to_dict(orient="records"),
    table3=df_tab.to_dict(orient="records"),
    by_arch=df_arch.to_dict(orient="records"),
    verdict=verdict,
    runtime_s=time.time() - T_START,
)
p = fl.save_json(summary, "e1_battery_summary.json")
print(f"\n  summary -> {p}")
print(f"  {elapsed()} DONE")
