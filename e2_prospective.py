"""
E2 — prospective / early-data physics parameter estimation   (reviewer R1-1)

The submitted paper fits the Paris-law exponent beta from the FULL
run-to-failure trajectory of every unit (oracle access, admitted in
Limitations vii/viii).  R1-1 asks what happens if the physics has to be
estimated from only the first 10-20 % of each unit's life, as it must be in
deployment.

Protocols compared (6 PRONOSTIA Learning_set bearings, LSTM, win=20):

  ORACLE      per-condition median of FULL-trajectory fits, clamped [1.5,6]
              (exactly what the paper does)
  EARLY-10    fl.estimate_beta(hi, frac=0.10) per bearing, clamped
  EARLY-20    fl.estimate_beta(hi, frac=0.20) per bearing, clamped
  LOO-FLEET   fl.condition_median_beta(..., exclude=this bearing): beta comes
              only from the OTHER bearings of the same operating condition
  EARLY20x1.3 EARLY-20 with a deliberate +30 % upward bias (the paper's own
              sensitivity analysis: over-estimating beta costs +4.6 % RMSE,
              under-estimating costs +55.7 %)

The LINEAR baseline uses no physics at all, so it is identical under every
protocol -> trained once per (bearing, seed) and reused.  Fisher runs are
memoised on the effective beta, because several protocols collapse onto the
same clamped value.

Both metrics are always reported:
  rmse_label = prediction vs MEASURED HI  (the submitted paper's metric)
  rmse_tau   = prediction inverted through its own label back to tau
               (label-invariant, the fair cross-label comparison)
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import fisher_lab as fl  # noqa: E402

T_START = time.time()

CLAMP = (1.5, 6.0)
SEEDS = fl.SEEDS[:3]          # 42, 7, 13  -- cut from 5 to 3 for the CPU budget
EPOCHS = 60
ARCH = "lstm"
LABELS = ("linear", "fisher")
FRAC_SWEEP = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00)


def clamp(b):
    return float(np.clip(b, *CLAMP))


def on_bound(b, tol=1e-9):
    return bool(abs(b - CLAMP[0]) < tol or abs(b - CLAMP[1]) < tol)


# ============================================================================
fl.banner("E2.0  data + oracle reproduction")
bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
names = sorted(bearings)
cond_oracle = fl.condition_median_beta(bearings, clip=CLAMP)
print(f"  bearings: {names}")
print("  ORACLE per-condition median beta (clamped [1.5,6.0]):")
for c in sorted(cond_oracle):
    print(f"    cond {c}: beta={cond_oracle[c]:.4f}  "
          f"CVI={fl.compute_CVI(fl.y_power, fl.TAU, beta=cond_oracle[c]):.3f}  "
          f"Delta={fl.delta_powerlaw(cond_oracle[c]):.4f}")
print("  (paper: beta {1.50, 5.32, 6.00}, CVI {0.58, 2.02, 2.18})")

# theory note: for y*=1-tau^beta with constant sigma, sqrt(I) ~ tau^(beta-1),
# so Theorem 1 gives g*(tau) = 1 - tau^beta = y*(tau) exactly.
dmax = 0.0
for b in (1.5, 3.0, 6.0):
    _, gg = fl.standard_label_fns("power", beta=b)
    dmax = max(dmax, float(np.abs(gg["fisher"] - gg["physics"]).max()))
print(f"\n  check: for the power law with homoscedastic noise the Fisher label "
      f"equals the physics label, max|g*-y*| = {dmax:.2e}\n"
      f"  => on PRONOSTIA the 'Fisher-optimal' label carries no information "
      f"beyond beta itself; the physics label is therefore not trained "
      f"separately.")

# ============================================================================
fl.banner("E2.1  beta under each estimation protocol")

# --- frac sweep (instability of the early fits) ------------------------------
sweep_rows = []
for nm in names:
    hi = bearings[nm]["hi"]
    n = len(hi)
    row = dict(bearing=nm, cond=bearings[nm]["cond"], n_cycles=n)
    for f in FRAC_SWEEP:
        b = fl.estimate_beta(hi, frac=f)
        row[f"beta_raw_f{int(f*100):03d}"] = np.nan if b is None else b
        row[f"beta_clamped_f{int(f*100):03d}"] = np.nan if b is None else clamp(b)
        k = max(int(round(f * n)), 5)
        row[f"hi_drop_f{int(f*100):03d}"] = float(1.0 - hi[:k][-1])
    sweep_rows.append(row)
df_sweep = pd.DataFrame(sweep_rows)
print("  raw (UNclamped) beta vs fraction of life used for the fit:")
hdr = "  " + f"{'bearing':<12}" + "".join(f"{int(f*100):>10d}%" for f in FRAC_SWEEP)
print(hdr)
for _, r in df_sweep.iterrows():
    cells = []
    for f in FRAC_SWEEP:
        v = r[f"beta_raw_f{int(f*100):03d}"]
        cells.append("      None" if not np.isfinite(v) else f"{v:>11.4f}")
    print(f"  {r['bearing']:<12}" + "".join(cells))
print("\n  HI drop (1-hi) available at the end of the fitting window:")
for _, r in df_sweep.iterrows():
    print(f"  {r['bearing']:<12}" + "".join(
        f"{r[f'hi_drop_f{int(f*100):03d}']:>11.4f}" for f in FRAC_SWEEP))

# --- identifiability diagnostic ---------------------------------------------
print("\n  why the early fits collapse: monotone_hi() is an envelope "
      "(maximum.accumulate),\n  so early in life it is a STAIRCASE that is "
      "constant over the whole fitting window.\n  If log(1-hi) is constant the "
      "log-log OLS slope is exactly 0 -> beta unidentifiable.")
ident_rows = []
for nm in names:
    hi = bearings[nm]["hi"]
    n = len(hi)
    tau = np.linspace(0.0, 1.0, n)
    for f in (0.10, 0.20):
        k = max(int(round(f * n)), 5)
        w, tw = hi[:k], tau[:k]
        valid = (w > 0.05) & (w < 0.92) & (tw > 0.10)
        used_primary = int(valid.sum())
        if used_primary < 15:
            valid = (tw > 0.05) & (tw < 0.95)
        d = 1.0 - w[valid]
        n_uniq = int(len(np.unique(np.round(d, 12))))
        ident_rows.append(dict(
            bearing=nm, frac=f, k=k, n_used=int(valid.sum()),
            n_used_primary_mask=used_primary,
            n_distinct_1_minus_hi=n_uniq,
            span_1_minus_hi=float(d.max() - d.min()),
            identifiable=bool(n_uniq > 1)))
        print(f"    {nm:<12} frac={f:.2f}  points_used={int(valid.sum()):>4}  "
              f"distinct(1-hi)={n_uniq:>3}  span={d.max()-d.min():.2e}  "
              f"{'IDENTIFIABLE' if n_uniq > 1 else 'DEGENERATE (slope==0)'}")
df_ident = pd.DataFrame(ident_rows)

# --- the five protocols ------------------------------------------------------
proto_rows = []
BETA = {}          # BETA[(bearing, protocol)] = effective beta
for nm in names:
    b = bearings[nm]
    hi, cond = b["hi"], b["cond"]
    raw_full = b["beta_raw"]
    e10 = fl.estimate_beta(hi, frac=0.10)
    e20 = fl.estimate_beta(hi, frac=0.20)
    loo_map = fl.condition_median_beta(bearings, clip=CLAMP, exclude=nm)
    fallback_used = []
    if e10 is None:
        e10 = float(np.mean(CLAMP)); fallback_used.append("e10")
    if e20 is None:
        e20 = float(np.mean(CLAMP)); fallback_used.append("e20")

    b_oracle = cond_oracle[cond]
    b_e10 = clamp(e10)
    b_e20 = clamp(e20)
    b_loo = loo_map[cond]
    b_bias = clamp(1.3 * b_e20)

    for p, bv, rawv in (("ORACLE", b_oracle, np.median(
                            [bearings[o]["beta_raw"] for o in names
                             if bearings[o]["cond"] == cond])),
                        ("EARLY10", b_e10, e10),
                        ("EARLY20", b_e20, e20),
                        ("LOO", b_loo, np.median(
                            [bearings[o]["beta_raw"] for o in names
                             if bearings[o]["cond"] == cond and o != nm])),
                        ("EARLY20x1.3", b_bias, 1.3 * b_e20)):
        BETA[(nm, p)] = bv
        proto_rows.append(dict(
            bearing=nm, cond=cond, n_cycles=len(hi), protocol=p,
            beta_raw=float(rawv), beta_used=bv, on_clamp_bound=on_bound(bv),
            clamp_bound=("lower" if abs(bv - CLAMP[0]) < 1e-9 else
                         "upper" if abs(bv - CLAMP[1]) < 1e-9 else "none"),
            CVI=fl.compute_CVI(fl.y_power, fl.TAU, beta=bv),
            Delta=fl.delta_powerlaw(bv),
            beta_err_vs_oracle=bv - b_oracle,
            fallback=",".join(fallback_used) if fallback_used else ""))
df_proto = pd.DataFrame(proto_rows)

print("\n  effective beta per bearing per protocol "
      "(raw fit -> clamped value used):")
piv_raw = df_proto.pivot(index="bearing", columns="protocol", values="beta_raw")
piv_use = df_proto.pivot(index="bearing", columns="protocol", values="beta_used")
order = ["ORACLE", "EARLY10", "EARLY20", "LOO", "EARLY20x1.3"]
print(f"  {'bearing':<12}" + "".join(f"{p:>16}" for p in order))
for nm in names:
    print(f"  {nm:<12}" + "".join(
        f"{piv_raw.loc[nm, p]:>8.3f}->{piv_use.loc[nm, p]:<7.3f}" for p in order))

print("\n  clamp accounting (how many of the 6 bearings sit ON a clamp bound):")
for p in order:
    sub = df_proto[df_proto.protocol == p]
    nb = int(sub.on_clamp_bound.sum())
    lo = int((sub.clamp_bound == "lower").sum())
    up = int((sub.clamp_bound == "upper").sum())
    print(f"    {p:<12} {nb}/6 on a bound  (lower 1.5: {lo}, upper 6.0: {up})"
          f"   => clamp is {'LOAD-BEARING' if nb >= 3 else 'partly active'}")

print("\n  |beta - oracle beta| per protocol (mean over bearings):")
for p in order:
    sub = df_proto[df_proto.protocol == p]
    print(f"    {p:<12} mean|dbeta|={sub.beta_err_vs_oracle.abs().mean():.3f}  "
          f"max|dbeta|={sub.beta_err_vs_oracle.abs().max():.3f}")

fl.save_csv(df_sweep, "e2_beta_frac_sweep.csv")
fl.save_csv(df_ident, "e2_identifiability.csv")
fl.save_csv(df_proto, "e2_beta_protocols.csv")

# ============================================================================
fl.banner("E2.2  train + evaluate under every protocol")
print(f"  arch={ARCH} epochs={EPOCHS} seeds={SEEDS} win={fl.BEARING_WIN} "
      f"split=0.7 (test window tau in [0.70,1.00])")

cache = {}          # (bearing, label, beta_key, seed) -> metrics dict
run_rows = []
n_trained = 0

for nm in names:
    hi = bearings[nm]["hi"]
    for seed in SEEDS:
        for p in order:
            beta = BETA[(nm, p)]
            fns, grids = fl.standard_label_fns("power", beta=beta)
            ds = fl.build_dataset(hi, fns, fl.BEARING_WIN, split=0.7,
                                  extra="bearing")
            for lab in LABELS:
                # the linear label does not depend on beta at all
                bkey = "na" if lab == "linear" else round(beta, 6)
                key = (nm, lab, bkey, seed)
                if key not in cache:
                    t0 = time.time()
                    net = fl.train_net(ds["Xtr"], ds[f"{lab}_tr"], arch=ARCH,
                                       seed=seed, epochs=EPOCHS, threads=2)
                    m = fl.evaluate(net, ds, lab, grids)
                    cache[key] = dict(
                        rmse_label=m["rmse_label"], rmse_tau=m["rmse_tau"],
                        rmse_rul=m["rmse_rul"], mae_tau=m["mae_tau"],
                        rmse_own_target=m["rmse_own_target"],
                        secs=time.time() - t0)
                    n_trained += 1
                    print(f"    [{n_trained:>3}] {nm:<12} {p:<12} {lab:<7} "
                          f"seed={seed:<5} beta={beta:.3f}  "
                          f"rmse_label={m['rmse_label']:.4f} "
                          f"rmse_tau={m['rmse_tau']:.4f}  "
                          f"({cache[key]['secs']:.0f}s, "
                          f"elapsed {(time.time()-T_START)/60:.1f}m)",
                          flush=True)
                r = cache[key]
                run_rows.append(dict(bearing=nm, cond=bearings[nm]["cond"],
                                     protocol=p, label=lab, seed=seed,
                                     beta_used=beta, **{k: v for k, v in r.items()
                                                        if k != "secs"}))

df_runs = pd.DataFrame(run_rows)
fl.save_csv(df_runs, "e2_runs.csv")
print(f"\n  distinct network trainings actually performed: {n_trained} "
      f"(memoised over protocols that share a clamped beta)")

# ============================================================================
fl.banner("E2.3  results per protocol")

# mean over seeds first, then over bearings
per_bs = (df_runs.groupby(["bearing", "cond", "protocol", "label"])
          [["rmse_label", "rmse_tau", "rmse_rul", "mae_tau"]]
          .agg(["mean", "std"]))
per_bs.columns = ["_".join(c) for c in per_bs.columns]
per_bs = per_bs.reset_index()
fl.save_csv(per_bs, "e2_per_bearing_protocol.csv")

# improvement fisher vs linear, per bearing / protocol / seed
imp_rows = []
for (nm, p, seed), g in df_runs.groupby(["bearing", "protocol", "seed"]):
    lin = g[g.label == "linear"].iloc[0]
    fis = g[g.label == "fisher"].iloc[0]
    imp_rows.append(dict(
        bearing=nm, cond=g.cond.iloc[0], protocol=p, seed=seed,
        beta_used=fis.beta_used,
        rmse_label_linear=lin.rmse_label, rmse_label_fisher=fis.rmse_label,
        imp_label=fl.improvement(lin.rmse_label, fis.rmse_label),
        rmse_tau_linear=lin.rmse_tau, rmse_tau_fisher=fis.rmse_tau,
        imp_tau=fl.improvement(lin.rmse_tau, fis.rmse_tau)))
df_imp = pd.DataFrame(imp_rows)
fl.save_csv(df_imp, "e2_improvements.csv")

print("  per-bearing (mean over %d seeds), fisher vs linear:" % len(SEEDS))
print(f"  {'bearing':<12}{'protocol':<13}{'beta':>6}"
      f"{'rmseL_lin':>11}{'rmseL_fis':>11}{'impL%':>9}"
      f"{'rmseT_lin':>11}{'rmseT_fis':>11}{'impT%':>9}")
for nm in names:
    for p in order:
        s = df_imp[(df_imp.bearing == nm) & (df_imp.protocol == p)]
        print(f"  {nm:<12}{p:<13}{s.beta_used.iloc[0]:>6.2f}"
              f"{s.rmse_label_linear.mean():>11.4f}{s.rmse_label_fisher.mean():>11.4f}"
              f"{s.imp_label.mean():>9.1f}"
              f"{s.rmse_tau_linear.mean():>11.4f}{s.rmse_tau_fisher.mean():>11.4f}"
              f"{s.imp_tau.mean():>9.1f}")
    print()

# group means (unweighted mean over the 6 bearings of the seed-mean)
bmean = (df_imp.groupby(["bearing", "protocol"])
         [["rmse_label_linear", "rmse_label_fisher", "imp_label",
           "rmse_tau_linear", "rmse_tau_fisher", "imp_tau"]].mean().reset_index())
grp = bmean.groupby("protocol").mean(numeric_only=True).loc[order]
grp_sd = bmean.groupby("protocol").std(numeric_only=True).loc[order]

print("  GROUP MEAN over the 6 bearings (unweighted; +-  = sd across bearings):")
print(f"  {'protocol':<13}{'rmseL_lin':>11}{'rmseL_fis':>11}{'impL%':>9}"
      f"{'rmseT_lin':>11}{'rmseT_fis':>11}{'impT%':>9}")
for p in order:
    r = grp.loc[p]
    print(f"  {p:<13}{r.rmse_label_linear:>11.4f}{r.rmse_label_fisher:>11.4f}"
          f"{r.imp_label:>9.1f}{r.rmse_tau_linear:>11.4f}"
          f"{r.rmse_tau_fisher:>11.4f}{r.imp_tau:>9.1f}")
print(f"  {'(sd)':<13}{grp_sd.loc[order[0]].rmse_label_linear:>11.4f}"
      + "".join(f"{grp_sd.loc[p].imp_tau:>9.1f}" for p in order))

# ---------------------------------------------------------------------------
# how much of the ORACLE gain survives?
# ---------------------------------------------------------------------------
print("\n  RETENTION of the oracle advantage (group means).")
print("  gain = rmse(linear) - rmse(fisher); retention = gain_p / gain_oracle")
ret_rows = []
for metric, lin_c, fis_c in (("rmse_label", "rmse_label_linear", "rmse_label_fisher"),
                             ("rmse_tau", "rmse_tau_linear", "rmse_tau_fisher")):
    g_or = grp.loc["ORACLE", lin_c] - grp.loc["ORACLE", fis_c]
    for p in order:
        g_p = grp.loc[p, lin_c] - grp.loc[p, fis_c]
        ret_rows.append(dict(metric=metric, protocol=p,
                             gain=g_p, gain_oracle=g_or,
                             retention_pct=100.0 * g_p / g_or,
                             # the ratio is only interpretable when the oracle
                             # itself gains; in tau space it does NOT (the
                             # oracle Fisher label is worse than linear), so
                             # negative/negative fakes a positive retention.
                             retention_interpretable=bool(g_or > 0),
                             imp_pct=grp.loc[p, "imp_label" if metric ==
                                             "rmse_label" else "imp_tau"]))
        print(f"    {metric:<11}{p:<13} gain={g_p:+.4f}  "
              f"improvement={ret_rows[-1]['imp_pct']:+6.1f}%  "
              f"retention={100.0*g_p/g_or:>6.1f}% of oracle")
df_ret = pd.DataFrame(ret_rows)
fl.save_csv(df_ret, "e2_retention.csv")

# per-bearing retention in tau space (the fair metric)
print("\n  per-bearing retention in tau space:")
for nm in names:
    bm = bmean[bmean.bearing == nm].set_index("protocol")
    g_or = bm.loc["ORACLE", "rmse_tau_linear"] - bm.loc["ORACLE", "rmse_tau_fisher"]
    cells = []
    for p in order:
        g_p = bm.loc[p, "rmse_tau_linear"] - bm.loc[p, "rmse_tau_fisher"]
        cells.append(f"{100.0*g_p/g_or:>9.1f}%")
    print(f"    {nm:<12}" + "".join(cells) + f"   (oracle gain {g_or:+.4f})")

# how many bearings does fisher still beat linear on?
print("\n  bearings where fisher still beats linear (seed-mean):")
for p in order:
    bm = bmean[bmean.protocol == p]
    wl = int((bm.rmse_label_fisher < bm.rmse_label_linear).sum())
    wt = int((bm.rmse_tau_fisher < bm.rmse_tau_linear).sum())
    print(f"    {p:<13} rmse_label {wl}/6   rmse_tau {wt}/6")

# ============================================================================
fl.banner("E2.4  figure")
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

cols = plt.cm.tab10(np.linspace(0, 1, 10))
a = ax[0, 0]
for i, nm in enumerate(names):
    y = [df_sweep.loc[df_sweep.bearing == nm,
                      f"beta_raw_f{int(f*100):03d}"].iloc[0] for f in FRAC_SWEEP]
    a.plot([f * 100 for f in FRAC_SWEEP], y, "o-", ms=4, color=cols[i], label=nm)
a.axhspan(CLAMP[0], CLAMP[1], color="0.85", zorder=0, label="clamp [1.5,6]")
a.set_yscale("symlog", linthresh=1.0)
a.set_xlabel("fraction of life used for the fit (%)")
a.set_ylabel(r"raw (unclamped) $\beta$")
a.set_title("(a) early-window fits are unidentifiable")
a.legend(fontsize=7, ncol=2)
a.grid(alpha=.3)

a = ax[0, 1]
for i, nm in enumerate(names):
    y = [df_sweep.loc[df_sweep.bearing == nm,
                      f"beta_clamped_f{int(f*100):03d}"].iloc[0] for f in FRAC_SWEEP]
    a.plot([f * 100 for f in FRAC_SWEEP], y, "o-", ms=4, color=cols[i], label=nm)
a.axhline(CLAMP[0], ls="--", c="k", lw=.8)
a.axhline(CLAMP[1], ls="--", c="k", lw=.8)
a.set_xlabel("fraction of life used for the fit (%)")
a.set_ylabel(r"clamped $\beta$ actually used")
a.set_title("(b) after clamping, early data -> $\\beta=1.5$")
a.grid(alpha=.3)

x = np.arange(len(order))
a = ax[1, 0]
a.bar(x - .2, [grp.loc[p, "rmse_label_fisher"] for p in order], .4,
      label="fisher", color="#3b76af")
a.bar(x + .2, [grp.loc[p, "rmse_label_linear"] for p in order], .4,
      label="linear", color="#c0504d")
a.set_xticks(x); a.set_xticklabels(order, rotation=20, fontsize=8)
a.set_ylabel("rmse_label (paper's metric)")
a.set_title("(c) submitted metric")
a.legend(fontsize=8); a.grid(alpha=.3, axis="y")

a = ax[1, 1]
a.bar(x - .2, [grp.loc[p, "rmse_tau_fisher"] for p in order], .4,
      label="fisher", color="#3b76af")
a.bar(x + .2, [grp.loc[p, "rmse_tau_linear"] for p in order], .4,
      label="linear", color="#c0504d")
a.set_xticks(x); a.set_xticklabels(order, rotation=20, fontsize=8)
a.set_ylabel(r"rmse_$\tau$ (label-invariant)")
a.set_title(r"(d) fair metric")
a.legend(fontsize=8); a.grid(alpha=.3, axis="y")

fig.suptitle("E2  prospective physics estimation (PRONOSTIA Learning_set, "
             f"LSTM, {len(SEEDS)} seeds)")
fig.tight_layout()
pdf = f"{fl.FIG_DIR}\\e2_prospective.pdf"
fig.savefig(pdf, bbox_inches="tight")
print(f"  wrote {pdf}")

# ============================================================================
summary = dict(
    experiment="E2",
    seeds=SEEDS, epochs=EPOCHS, arch=ARCH, win=fl.BEARING_WIN,
    n_bearings=len(names), n_trainings=n_trained,
    runtime_min=(time.time() - T_START) / 60.0,
    oracle_cond_beta=cond_oracle,
    beta_used={f"{nm}|{p}": BETA[(nm, p)] for nm in names for p in order},
    clamp_on_bound={p: int(df_proto[(df_proto.protocol == p)].on_clamp_bound.sum())
                    for p in order},
    group_means={p: {k: float(grp.loc[p, k]) for k in grp.columns} for p in order},
    retention=df_ret.to_dict("records"),
    fisher_equals_physics_maxabs=dmax,
    note=("power-law + homoscedastic noise => Fisher label == physics label; "
          "linear label is protocol-independent (uses no physics)."),
)
print("\n" + fl.save_json(summary, "e2_summary.json"))
print(f"\nTotal runtime {(time.time()-T_START)/60:.1f} min")
