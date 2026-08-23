"""
E0 — reproduction check.

Before running any new experiment, confirm the harness reproduces the physics
parameters and diagnostics reported in the submitted manuscript:
    beta  = {1.50, 5.32, 6.00}   over the three PRONOSTIA operating conditions
    CVI   = {0.58, 2.02, 2.18}
    battery CVI in [4.65, 7.82]

Also reports, for the batteries, the difference between the hard-coded
(alpha_b, b) of notebook v12 and a real least-squares fit — needed for R1-2
and R2-6.
"""
import numpy as np
import pandas as pd

import fisher_lab as fl

fl.banner("E0.1  PRONOSTIA Learning_set — health indicators and beta")
bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
rows = []
for name in sorted(bearings):
    b = bearings[name]
    rows.append(dict(bearing=name, cond=b["cond"], n_cycles=len(b["rms"]),
                     beta_raw=b["beta_raw"]))
    print(f"  {name:<12} cond={b['cond']}  n={len(b['rms']):>5}  "
          f"beta_raw={b['beta_raw']:.3f}")

cond_med = fl.condition_median_beta(bearings)
print("\n  per-condition median beta (clamped to [1.5, 6.0]):")
for c in sorted(cond_med):
    print(f"    condition {c}: beta={cond_med[c]:.2f}  "
          f"CVI={fl.compute_CVI(fl.y_power, fl.TAU, beta=cond_med[c]):.2f}  "
          f"Delta={fl.delta_powerlaw(cond_med[c]):.4f}")

print("\n  paper reports beta = {1.50, 5.32, 6.00}, CVI = {0.58, 2.02, 2.18}")

df_b = pd.DataFrame(rows)
df_b["beta_cond"] = df_b["cond"].map(cond_med)
df_b["CVI"] = df_b["beta_cond"].map(lambda b: fl.compute_CVI(fl.y_power, fl.TAU, beta=b))
df_b["Delta"] = df_b["beta_cond"].map(fl.delta_powerlaw)
fl.save_csv(df_b, "e0_bearing_params.csv")

fl.banner("E0.2  NASA batteries — hard-coded vs fitted (alpha_b, b)")
rows = []
for cell in fl.BATTERY_CELLS:
    soh, caps = fl.load_battery_capacity(cell)
    sub = fl.CELL_KW_SUBMITTED[cell]
    fit = fl.fit_battery_params(soh)

    # goodness of fit of the submitted (hard-coded) parameters
    tau = np.linspace(0, 1, len(soh))
    pred_sub = fl.y_battery(tau, **sub)
    sse_sub = float(np.sum((soh - pred_sub) ** 2))
    tot = float(np.sum((soh - soh.mean()) ** 2)) + 1e-12
    r2_sub = 1.0 - sse_sub / tot

    cvi_sub = fl.compute_CVI(fl.y_battery, fl.TAU, **sub)
    cvi_fit = fl.compute_CVI(fl.y_battery, fl.TAU, ab=fit["ab"], b=fit["b"])

    rows.append(dict(cell=cell, n_cycles=len(soh),
                     ab_submitted=sub["ab"], b_submitted=sub["b"],
                     r2_submitted=r2_sub, CVI_submitted=cvi_sub,
                     ab_fitted=fit["ab"], b_fitted=fit["b"],
                     r2_fitted=fit["r2"], CVI_fitted=cvi_fit))
    print(f"  {cell}: n={len(soh):>4}")
    print(f"     submitted  ab={sub['ab']:.2f} b={sub['b']:.2f}  "
          f"R2={r2_sub:+.4f}  CVI={cvi_sub:.2f}")
    print(f"     fitted     ab={fit['ab']:.2f} b={fit['b']:.2f}  "
          f"R2={fit['r2']:+.4f}  CVI={cvi_fit:.2f}")

df_c = pd.DataFrame(rows)
fl.save_csv(df_c, "e0_battery_params.csv")
print("\n  paper reports battery CVI in [4.65, 7.82]")

fl.banner("E0.3  label geometry sanity checks")
print(f"  PW-linear (Rmax=0.8) is identical to the linear label for "
      f"tau >= {fl.pw_linear_breakpoint(0.8):.2f}")
print("  train/test split is 70/30 in time, so the test window is "
      "tau in [0.70, 1.00]")
print("  => on the test window the two labels coincide exactly; they can only "
      "differ through training.")
for rmax in (0.9, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2):
    bp = fl.pw_linear_breakpoint(rmax)
    print(f"    Rmax={rmax:.1f} -> differs from linear only for tau < {bp:.2f}"
          f"   {'(inside test window)' if bp > 0.70 else ''}")
print("\nDone.")
