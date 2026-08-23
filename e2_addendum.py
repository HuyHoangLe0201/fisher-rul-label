"""
E2 addendum — corrected reporting + residual-oracle diagnostics.

Three things the main script left incomplete:

1. In tau space the ORACLE gain is NEGATIVE on 5 of 6 bearings, so the
   "retention = gain_p / gain_oracle" ratio printed by e2_prospective.py is
   uninterpretable there (negative/negative -> spurious positive).  This file
   re-reports tau space in absolute terms and with a sign test.
2. Per-bearing retention in LABEL space (the submitted metric), which the main
   script only reported as a group mean.
3. Residual oracle leakage: fl.estimate_beta(hi, frac=f) still normalises the
   time axis by the TOTAL life (tau = linspace(0,1,n_full)).  A truly
   prospective estimator does not know the total life.  Quantify the
   difference against a window-normalised fit.
"""
import numpy as np
import pandas as pd
from scipy import stats

import fisher_lab as fl

order = ["ORACLE", "EARLY10", "EARLY20", "LOO", "EARLY20x1.3"]
df = pd.read_csv(f"{fl.RESULT_DIR}\\e2_improvements.csv")
names = sorted(df.bearing.unique())

bmean = (df.groupby(["bearing", "protocol"])
         [["rmse_label_linear", "rmse_label_fisher", "imp_label",
           "rmse_tau_linear", "rmse_tau_fisher", "imp_tau"]].mean().reset_index())

fl.banner("A1  LABEL space (the submitted metric): per-bearing retention")
print(f"  {'bearing':<12}" + "".join(f"{p:>13}" for p in order)
      + "   oracle_gain")
rows = []
for nm in names:
    bm = bmean[bmean.bearing == nm].set_index("protocol")
    g_or = bm.loc["ORACLE", "rmse_label_linear"] - bm.loc["ORACLE", "rmse_label_fisher"]
    cells = []
    for p in order:
        g_p = bm.loc[p, "rmse_label_linear"] - bm.loc[p, "rmse_label_fisher"]
        cells.append(f"{100*g_p/g_or:>12.1f}%")
        rows.append(dict(bearing=nm, protocol=p, metric="rmse_label",
                         gain=g_p, gain_oracle=g_or,
                         retention_pct=100 * g_p / g_or,
                         oracle_gain_positive=bool(g_or > 0)))
    print(f"  {nm:<12}" + "".join(cells) + f"   {g_or:+.4f}")

fl.banner("A2  TAU space (label-invariant): absolute numbers, no ratios")
print("  the ORACLE Fisher label is WORSE than linear on 5/6 bearings, so a")
print("  'fraction of the oracle gain retained' ratio is meaningless here.\n")
print(f"  {'bearing':<12}{'rmseT_lin':>11}" + "".join(f"{p:>13}" for p in order))
for nm in names:
    bm = bmean[bmean.bearing == nm].set_index("protocol")
    print(f"  {nm:<12}{bm.loc['ORACLE','rmse_tau_linear']:>11.4f}"
          + "".join(f"{bm.loc[p,'rmse_tau_fisher']:>13.4f}" for p in order))
print(f"\n  {'GROUP MEAN':<12}{bmean.rmse_tau_linear.mean():>11.4f}"
      + "".join(f"{bmean[bmean.protocol==p].rmse_tau_fisher.mean():>13.4f}"
                for p in order))

print("\n  paired comparison across the 6 bearings (fisher vs linear):")
for metric, lc, fc in (("rmse_label", "rmse_label_linear", "rmse_label_fisher"),
                       ("rmse_tau", "rmse_tau_linear", "rmse_tau_fisher")):
    for p in order:
        bm = bmean[bmean.protocol == p]
        d = bm[fc].to_numpy() - bm[lc].to_numpy()      # negative = fisher better
        w = int((d < 0).sum())
        try:
            tp = stats.ttest_rel(bm[fc], bm[lc]).pvalue
            wp = stats.wilcoxon(bm[fc], bm[lc]).pvalue
        except Exception:
            tp = wp = np.nan
        print(f"    {metric:<11}{p:<13} fisher better on {w}/6  "
              f"mean_delta={d.mean():+.4f}  paired-t p={tp:.3f}  "
              f"wilcoxon p={wp:.3f}")
        rows.append(dict(bearing="ALL", protocol=p, metric=metric,
                         n_fisher_better=w, mean_delta=float(d.mean()),
                         ttest_p=float(tp), wilcoxon_p=float(wp)))

fl.banner("A3  instability of the early beta fits")
sw = pd.read_csv(f"{fl.RESULT_DIR}\\e2_beta_frac_sweep.csv")
ide = pd.read_csv(f"{fl.RESULT_DIR}\\e2_identifiability.csv")
print(f"  {'bearing':<12}{'b@10%':>10}{'b@20%':>10}{'b@100%':>10}"
      f"{'range':>10}{'ratio_max/min':>15}{'degenerate':>12}")
inst = []
for nm in names:
    r = sw[sw.bearing == nm].iloc[0]
    v = np.array([r["beta_raw_f010"], r["beta_raw_f020"], r["beta_raw_f100"]])
    deg = int((np.abs(v[:2]) < 1e-6).sum())
    rng = float(np.max(v) - np.min(v))
    nz = np.abs(v[np.abs(v) > 1e-6])
    ratio = float(nz.max() / nz.min()) if len(nz) > 1 else np.nan
    print(f"  {nm:<12}{v[0]:>10.4f}{v[1]:>10.4f}{v[2]:>10.4f}{rng:>10.4f}"
          f"{ratio:>15.1f}{deg:>12d}")
    inst.append(dict(bearing=nm, beta_f10=v[0], beta_f20=v[1], beta_f100=v[2],
                     range=rng, ratio_max_over_min=ratio, n_degenerate_early=deg))
df_inst = pd.DataFrame(inst)
nd = int(ide.identifiable.eq(False).sum())
print(f"\n  {nd}/{len(ide)} early-window fits are exactly degenerate "
      f"(log(1-hi) constant -> OLS slope == 0).")
print("  frac=0.05 returns None for all 6 bearings (estimator refuses to fit).")
print("  the two identifiable early fits swing wildly against their own full fit:")
for nm in ("Bearing1_2", "Bearing2_1"):
    r = sw[sw.bearing == nm].iloc[0]
    print(f"    {nm}: beta@10%={r['beta_raw_f010']:.3f}  "
          f"beta@20%={r['beta_raw_f020']:.3f}  beta@100%={r['beta_raw_f100']:.3f}")

fl.banner("A4  residual oracle leakage in the 'early' protocols")
print("  fl.estimate_beta(hi, frac=f) measures tau against the FULL life, which")
print("  a prospective user does not know. Window-normalised refit for comparison:")
bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
leak = []
for nm in names:
    hi = bearings[nm]["hi"]
    n = len(hi)
    for f in (0.10, 0.20):
        k = max(int(round(f * n)), 5)
        b_lifenorm = fl.estimate_beta(hi, frac=f)
        b_winnorm = fl.estimate_beta(hi[:k], frac=1.0)
        print(f"    {nm:<12} frac={f:.2f}  life-normalised="
              f"{'None' if b_lifenorm is None else f'{b_lifenorm:>9.4f}'}  "
              f"window-normalised="
              f"{'None' if b_winnorm is None else f'{b_winnorm:>9.4f}'}")
        leak.append(dict(bearing=nm, frac=f,
                         beta_life_normalised=b_lifenorm,
                         beta_window_normalised=b_winnorm))
print("\n  both collapse to ~0 wherever the fit is degenerate, so the leak does")
print("  not rescue the early protocols; it only matters for Bearing1_2 (6.48 ->")
print("  7.99 at 20%). SEPARATE, LARGER LEAK: build_dataset() and every label")
print("  still use tau = linspace(0,1,n_full), i.e. the true total life, under")
print("  EVERY protocol including the early ones. E2 isolates the beta oracle")
print("  only; the time-axis oracle is untouched and remains a live R1-1 issue.")

df_rows = pd.DataFrame(rows)
fl.save_csv(df_rows, "e2_addendum_stats.csv")

# re-emit the retention table with the interpretability flag, so the tau-space
# rows of e2_retention.csv cannot be quoted as if they were real retention.
ret = pd.read_csv(f"{fl.RESULT_DIR}\\e2_retention.csv")
ret["retention_interpretable"] = ret.gain_oracle > 0
ret.loc[~ret.retention_interpretable, "retention_pct"] = np.nan
fl.save_csv(ret, "e2_retention_annotated.csv")
print("\n  e2_retention_annotated.csv: tau-space retention blanked "
      "(oracle gain negative -> ratio undefined).")
fl.save_csv(df_inst, "e2_addendum_instability.csv")
fl.save_csv(pd.DataFrame(leak), "e2_addendum_leakage.csv")
fl.save_json(dict(
    label_space_retention={f"{r['bearing']}|{r['protocol']}": r["retention_pct"]
                           for r in rows if r["bearing"] != "ALL"},
    tau_space_group_mean_linear=float(bmean.rmse_tau_linear.mean()),
    tau_space_group_mean_fisher={p: float(bmean[bmean.protocol == p]
                                          .rmse_tau_fisher.mean()) for p in order},
    label_space_group_mean_linear=float(bmean.rmse_label_linear.mean()),
    label_space_group_mean_fisher={p: float(bmean[bmean.protocol == p]
                                            .rmse_label_fisher.mean())
                                   for p in order},
    n_degenerate_early_fits=nd, n_early_fits=int(len(ide)),
    caveat=("tau-space retention ratios are undefined: the oracle gain is "
            "negative on 5/6 bearings. build_dataset still uses the true total "
            "life to build tau under every protocol."),
), "e2_addendum.json")
print("\nDone.")
