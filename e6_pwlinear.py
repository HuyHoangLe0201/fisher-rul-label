"""
E6 — why the piecewise-linear (PW-linear) label fails to adapt.

Reviewer comment R2-4: "explain the essential reason why piecewise-linear labels
fail to adapt to the degradation characteristics".

The submitted manuscript reports a "<= 0.3%" gain of the PW-linear label over the
plain linear label and uses that number in the abstract, the highlights and the
conclusion.  FINDING C says that with Rmax = 0.8 the PW-linear label is
*pointwise identical* to the linear label for tau >= 1 - Rmax = 0.20, while the
70/30 in-time split puts the evaluation window at tau in [0.70, 1.00].  So the
headline number may be an artefact of the setup rather than a property of the
label.  There is also a definitional discrepancy:

    manuscript : ytilde(tau) = min{Rmax, 1 - tau}          ("paper"  variant)
    notebook v12: ytilde(tau) = 1 for tau < 1-Rmax, else 1-tau  ("code" variant)

Both coincide with the linear label for tau >= 1 - Rmax; they differ only in the
LEVEL of the flat early segment (Rmax vs 1.0), i.e. exactly in whether the
boundary condition g(0) = 1 holds.  That makes the pair a clean instrument for
separating the candidate mechanisms.

Structure
  E6.1  analytic geometry of the label family (both variants, 8 Rmax values)
  E6.2  Fisher-information mass and resolution deficit of the clipped region
  E6.3  theory prediction via the Theorem-2 risk functional J[g] = int I/|g'|
  E6.4  how many TRAINING samples are actually touched (real tau grids)
  E6.5  the sweep: 6 PRONOSTIA bearings x LSTM x 3 seeds x {linear, fisher,
        pwlinear at 8 Rmax (paper) and selected Rmax (code)}
  E6.6  aggregation, paired statistics, crossover
  E6.7  figure + machine-readable results

Everything is reported in BOTH metrics: rmse_label (the submitted paper's metric,
prediction vs the measured HI) and rmse_tau (label-invariant, the fair one).
"""
from __future__ import annotations

import os
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fisher_lab as fl  # noqa: E402

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
RMAX_GRID = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
RMAX_PAPER_MS = 0.8                 # the value used in the manuscript
SEEDS = fl.SEEDS[:3]                # 3 replicates (CPU-only, shared box)
ARCH = "lstm"
EPOCHS = 60
THREADS = 2                         # per worker, as instructed
WORKERS = 3                         # 3 x 2 threads on a shared 12-thread box
SPLIT = 0.7
BUDGET_S = 47 * 60                  # dispatch budget (wall clock)

# the 'code'-variant arm is run on a 3-bearing subset (one per operating
# condition) to fit the budget; the paper-vs-code comparison is then restricted
# to those same three units.
CODE_SUBSET = ["Bearing1_2", "Bearing2_2", "Bearing3_1"]

# priority groups: (tag, [(label, rmax, variant), ...], bearing_subset|None)
#   group order == scientific priority; a group is dispatched only if the
#   measured throughput says it still fits inside BUDGET_S.
GROUPS = [
    ("P0 references (linear, fisher)",
     [("linear", None, None), ("fisher", None, None)], None),
    ("P1 manuscript Rmax=0.8 ('paper')", [("pwlinear", 0.8, "paper")], None),
    ("P2 small Rmax (geometry says these MUST differ)",
     [("pwlinear", 0.2, "paper"), ("pwlinear", 0.3, "paper")], None),
    ("P3 mid Rmax", [("pwlinear", 0.4, "paper"), ("pwlinear", 0.6, "paper")], None),
    ("P4 'code' variant, 3-bearing subset (isolates the g(0)=1 boundary effect)",
     [("pwlinear", 0.8, "code"), ("pwlinear", 0.2, "code")], CODE_SUBSET),
    ("P5 paper Rmax=0.5 (curve fill-in)", [("pwlinear", 0.5, "paper")], None),
    ("P6 paper Rmax=0.7 (curve fill-in)", [("pwlinear", 0.7, "paper")], None),
    ("P7 paper Rmax=0.9 (curve fill-in)", [("pwlinear", 0.9, "paper")], None),
]

_G = {}


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------
def _init(bearings, betas):
    _G["bearings"] = bearings
    _G["betas"] = betas
    import torch
    torch.set_num_threads(THREADS)


def _run(task):
    name, label, rmax, variant, seed = task
    b = _G["bearings"][name]
    beta = _G["betas"][name]
    rm = RMAX_PAPER_MS if rmax is None else float(rmax)
    va = "paper" if variant is None else variant

    fns, grids = fl.standard_label_fns("power", beta=beta, rmax=rm,
                                       pw_variant=va)
    ds = fl.build_dataset(b["hi"], fns, fl.BEARING_WIN, split=SPLIT,
                          extra="bearing")
    t0 = time.time()
    net = fl.train_net(ds["Xtr"], ds[f"{label}_tr"], arch=ARCH, seed=seed,
                       epochs=EPOCHS, threads=THREADS)
    ev = fl.evaluate(net, ds, label, grids)
    return dict(bearing=name, cond=b["cond"], beta=beta,
                label=label, rmax=(np.nan if rmax is None else float(rmax)),
                variant=("-" if variant is None else variant), seed=seed,
                rmse_label=ev["rmse_label"], rmse_tau=ev["rmse_tau"],
                rmse_rul=ev["rmse_rul"], mae_tau=ev["mae_tau"],
                rmse_own_target=ev["rmse_own_target"],
                n_tr=len(ds["Xtr"]), n_te=len(ds["Xte"]),
                tau_te_min=float(ds["tau_te"].min()), secs=time.time() - t0)


# ---------------------------------------------------------------------------
# analytic helpers
# ---------------------------------------------------------------------------
def window_masks(tau, split_tau=0.7):
    return dict(full=np.ones_like(tau, bool),
                train=(tau <= split_tau),
                test=(tau > split_tau))


def curve_distance(tau, a, b, mask):
    """L1/L2 distance between two label curves restricted to a window."""
    t, d = tau[mask], (np.asarray(a) - np.asarray(b))[mask]
    if t.size < 2:
        return dict(L1=0.0, L2=0.0, mean_abs=0.0, rms=0.0, frac=0.0, maxabs=0.0)
    width = t[-1] - t[0]
    L1 = float(np.trapezoid(np.abs(d), t))
    L2 = float(np.sqrt(np.trapezoid(d ** 2, t)))
    return dict(L1=L1, L2=L2,
                mean_abs=L1 / max(width, 1e-12),
                rms=float(np.sqrt(np.trapezoid(d ** 2, t) / max(width, 1e-12))),
                frac=float(np.mean(np.abs(d) > 1e-12)),
                maxabs=float(np.max(np.abs(d))))


def info_mass_fraction(beta, a):
    """Analytic share of Fisher information (and of sqrt(I)) on tau < a,
    for y* = 1 - tau^beta with constant noise:
        I(tau) ∝ tau^(2beta-2)  ->  share = a^(2beta-1)
        sqrt(I) ∝ tau^(beta-1)  ->  share = a^beta
    """
    a = float(np.clip(a, 0.0, 1.0))
    return dict(I_share=a ** (2.0 * beta - 1.0), sqrtI_share=a ** beta)


def J_window(I, gprime, tau, lo, hi):
    """int_lo^hi I / |g'| dtau ; returns inf if g' == 0 where I > 0."""
    m = (tau >= lo) & (tau <= hi)
    t, Iw, gp = tau[m], I[m], np.abs(np.asarray(gprime, float))[m]
    bad = (gp <= 1e-12) & (Iw > 1e-14)
    if bad.any():
        return float("inf")
    gp = np.maximum(gp, 1e-12)
    return float(np.trapezoid(Iw / gp, t))


# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    log = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    def B(txt):
        fl.banner(txt)
        log.append("=" * 78)
        log.append(txt)
        log.append("=" * 78)

    # =====================================================================
    B("E6.0  setup")
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond_beta = fl.condition_median_beta(bearings)          # paper protocol
    betas = {n: cond_beta[b["cond"]] for n, b in bearings.items()}
    P(f"  bearings: {sorted(bearings)}")
    P(f"  oracle (full-record, per-condition median, clamped) beta = "
      f"{ {k: round(v, 2) for k, v in cond_beta.items()} }")
    for n in sorted(bearings):
        P(f"    {n:<12} cond={bearings[n]['cond']}  n={len(bearings[n]['rms']):>5}"
          f"  beta_used={betas[n]:.2f}")
    P(f"  arch={ARCH} epochs={EPOCHS} seeds={SEEDS} split={SPLIT} "
      f"workers={WORKERS} threads/worker={THREADS}")

    tau = fl.TAU_FINE
    lin = fl.y_linear(tau)

    # =====================================================================
    B("E6.1  analytic geometry: where does PW-linear differ from linear?")
    P("  windows: full tau in [0,1] | train tau <= 0.70 | test tau > 0.70")
    P("  (breakpoint tau_b = 1 - Rmax; the two labels are pointwise IDENTICAL "
      "for tau >= tau_b)")
    geo_rows = []
    for variant in ("paper", "code"):
        P(f"\n  --- variant '{variant}'"
          f"{'  (manuscript definition)' if variant == 'paper' else '  (notebook v12)'} ---")
        P(f"  {'Rmax':>5} {'tau_b':>6} | {'frac_full':>9} {'frac_tr':>8} "
          f"{'frac_te':>8} | {'L1_full':>8} {'L2_full':>8} | {'L1_tr':>8} "
          f"{'L2_tr':>8} | {'L1_te':>8} {'L2_te':>8} | {'maxabs':>7}")
        for rmax in RMAX_GRID:
            pw = fl.pw_linear(tau, rmax=rmax, variant=variant)
            m = window_masks(tau)
            d = {k: curve_distance(tau, pw, lin, mk) for k, mk in m.items()}
            row = dict(variant=variant, rmax=rmax,
                       tau_break=fl.pw_linear_breakpoint(rmax),
                       g_at_0=float(pw[0]), g_at_tau_break=float(
                           np.interp(fl.pw_linear_breakpoint(rmax), tau, pw)))
            for w in ("full", "train", "test"):
                for k in ("frac", "L1", "L2", "mean_abs", "rms", "maxabs"):
                    row[f"{k}_{w}"] = d[w][k]
            geo_rows.append(row)
            P(f"  {rmax:>5.1f} {row['tau_break']:>6.2f} | "
              f"{d['full']['frac']:>9.3f} {d['train']['frac']:>8.3f} "
              f"{d['test']['frac']:>8.3f} | {d['full']['L1']:>8.4f} "
              f"{d['full']['L2']:>8.4f} | {d['train']['L1']:>8.4f} "
              f"{d['train']['L2']:>8.4f} | {d['test']['L1']:>8.4f} "
              f"{d['test']['L2']:>8.4f} | {d['full']['maxabs']:>7.3f}")
    df_geo = pd.DataFrame(geo_rows)
    fl.save_csv(df_geo, "e6_geometry.csv")
    P("\n  closed forms (verified numerically above):")
    P("    both variants differ from linear on a set of measure (1 - Rmax);")
    P("    L1_full = (1-Rmax)^2 / 2,  L2_full = sqrt((1-Rmax)^3 / 3)  for BOTH")
    for rmax in (0.8, 0.5, 0.2):
        a = 1 - rmax
        P(f"      Rmax={rmax}: closed form L1={a**2/2:.4f} L2={np.sqrt(a**3/3):.4f}")
    P("    => the two variants are EQUIDISTANT from the linear label in L1/L2,")
    P("       yet g(0) = Rmax ('paper') vs g(0) = 1 ('code').  Any difference")
    P("       between them is therefore a pure boundary-condition effect.")
    P("    test window is touched only when 1 - Rmax > 0.70, i.e. Rmax < 0.30.")

    # =====================================================================
    B("E6.2  Fisher-information content of the clipped region")
    P("  For y* = 1 - tau^beta with constant noise: I(tau) ∝ tau^(2beta-2), so")
    P("  the share of total Fisher information on the clipped set tau < 1-Rmax")
    P("  is (1-Rmax)^(2beta-1), and the share of int sqrt(I) is (1-Rmax)^beta.")
    im_rows = []
    for cond in sorted(cond_beta):
        beta = cond_beta[cond]
        P(f"\n  condition {cond}  (beta = {beta:.2f}, "
          f"CVI = {fl.compute_CVI(fl.y_power, fl.TAU, beta=beta):.2f})")
        P(f"    {'Rmax':>5} {'clipped set':>12} {'I share':>12} {'sqrt(I) share':>14}")
        for rmax in RMAX_GRID:
            a = 1.0 - rmax
            sh = info_mass_fraction(beta, a)
            im_rows.append(dict(cond=cond, beta=beta, rmax=rmax, clipped_width=a,
                                **sh))
            P(f"    {rmax:>5.1f} {a:>12.2f} {sh['I_share']:>12.3e} "
              f"{sh['sqrtI_share']:>14.3e}")
    df_im = pd.DataFrame(im_rows)
    fl.save_csv(df_im, "e6_info_mass.csv")

    P("\n  resolution profile: the Fisher-optimal label has |g*'| = sqrt(I)/int sqrt(I)")
    P("  = beta tau^(beta-1) for the power law; linear and PW-linear both have")
    P("  |g'| = 1 wherever they are not flat.  Resolution ratio |g*'|/|g_pw'|:")
    sl_rows = []
    P(f"    {'beta':>5} " + " ".join(f"{f'tau={t}':>10}" for t in (0.5, 0.7, 0.85, 1.0)))
    for cond in sorted(cond_beta):
        beta = cond_beta[cond]
        vals = [beta * t ** (beta - 1) for t in (0.5, 0.7, 0.85, 1.0)]
        sl_rows.append(dict(cond=cond, beta=beta, **{
            f"ratio_tau{t}": v for t, v in zip((0.5, 0.7, 0.85, 1.0), vals)}))
        P(f"    {beta:>5.2f} " + " ".join(f"{v:>10.3f}" for v in vals))
    fl.save_csv(pd.DataFrame(sl_rows), "e6_slope_ratio.csv")
    P("  Rmax moves the flat region but NEVER changes the slope on the")
    P("  non-flat part: it is identically 1.  The PW-linear family has no")
    P("  degree of freedom that can produce the factor-beta resolution gain")
    P("  the Fisher label supplies at end of life.")

    # =====================================================================
    B("E6.3  theory prediction on the evaluation window (Theorem-2 functional)")
    P("  J[g] = int I/|g'| dtau is minimised by g* (Cauchy-Schwarz), and the")
    P("  RMSE in tau space scales like sqrt(J).  Restricted to the EVALUATION")
    P("  window tau in [0.70, 1.00]:")
    Jrows = []
    for cond in sorted(cond_beta):
        beta = cond_beta[cond]
        # analytic quantities for y* = 1 - tau^beta, constant noise:
        #   I = (beta tau^(beta-1))^2,  g* = 1 - tau^beta,  |g*'| = beta tau^(beta-1)
        I = (beta * tau ** (beta - 1.0)) ** 2
        gp_f = beta * tau ** (beta - 1.0)
        g_num = fl.fisher_label(fl.y_power, tau, beta=beta)
        P(f"\n  [check] analytic g* = 1-tau^beta vs harness fisher_label: "
          f"max|diff| = {np.max(np.abs(g_num - (1 - tau ** beta))):.2e}")
        J_lin = J_window(I, np.ones_like(tau), tau, 0.70, 1.0)
        J_fis = J_window(I, gp_f, tau, 0.70, 1.0)
        P(f"  condition {cond} (beta={beta:.2f}):  J_linear={J_lin:.4g}  "
          f"J_fisher={J_fis:.4g}  -> predicted RMSE reduction "
          f"{100*(1-np.sqrt(J_fis/J_lin)):.1f}%")
        for rmax in RMAX_GRID:
            # analytic slope of PW-linear: 0 on the clipped set, exactly 1 after
            gp_pw = np.where(tau > (1.0 - rmax), 1.0, 0.0)
            J_pw = J_window(I, gp_pw, tau, 0.70, 1.0)
            pred = (np.nan if not np.isfinite(J_pw)
                    else 100.0 * (1.0 - np.sqrt(J_pw / J_lin)))
            Jrows.append(dict(cond=cond, beta=beta, rmax=rmax, J_linear=J_lin,
                              J_fisher=J_fis, J_pwlinear=J_pw,
                              pred_gain_pw_pct=pred,
                              pred_gain_fisher_pct=100 * (1 - np.sqrt(J_fis / J_lin))))
            P(f"      Rmax={rmax:.1f}: J_pw={J_pw:<12.4g} predicted gain vs "
              f"linear = {('-inf (label not invertible on the window)' if not np.isfinite(J_pw) else f'{pred:+.2f}%')}")
    fl.save_csv(pd.DataFrame(Jrows), "e6_J_prediction.csv")
    P("\n  => the SAME functional that predicts the Fisher label's large gain")
    P("     predicts EXACTLY 0.00% for PW-linear at every Rmax >= 0.3, because")
    P("     |g'| = 1 on the whole evaluation window, i.e. PW-linear and linear")
    P("     have identical risk density there.  For Rmax < 0.3 the flat segment")
    P("     enters the window and J diverges (the label stops being invertible).")

    # =====================================================================
    B("E6.4  how many TRAINING samples actually see a different target?")
    ov_rows = []
    n_tr_by_bearing = {}
    P(f"  {'bearing':<12} {'n_tr':>5} {'n_te':>5} {'tau_tr range':>18} "
      + " ".join(f"{f'R{r}':>7}" for r in RMAX_GRID))
    for name in sorted(bearings):
        fns, _ = fl.standard_label_fns("power", beta=betas[name])
        ds = fl.build_dataset(bearings[name]["hi"], fns, fl.BEARING_WIN,
                              split=SPLIT)
        ttr, tte = ds["tau_tr"], ds["tau_te"]
        n_tr_by_bearing[name] = len(ttr)
        fr = []
        for rmax in RMAX_GRID:
            a = 1.0 - rmax
            f_tr = float(np.mean(ttr < a))
            f_te = float(np.mean(tte < a))
            fr.append(f_tr)
            ov_rows.append(dict(bearing=name, rmax=rmax, frac_train_modified=f_tr,
                                frac_test_modified=f_te, n_tr=len(ttr),
                                n_te=len(tte)))
        P(f"  {name:<12} {len(ttr):>5} {len(tte):>5} "
          f"[{ttr.min():.3f},{ttr.max():.3f}]".rjust(18)
          + " " + " ".join(f"{v:>7.3f}" for v in fr))
    df_ov = pd.DataFrame(ov_rows)
    fl.save_csv(df_ov, "e6_sample_overlap.csv")
    P("  (columns = fraction of TRAINING samples whose target differs from the")
    P("   linear label; the fraction of TEST samples is 0 for every Rmax >= 0.3)")
    P(f"  at the manuscript's Rmax=0.8, {100*df_ov[df_ov.rmax==0.8].frac_train_modified.mean():.1f}% "
      f"of training targets are modified on average, and "
      f"{100*df_ov[df_ov.rmax==0.8].frac_test_modified.mean():.1f}% of test targets.")

    # =====================================================================
    B("E6.5  the sweep")
    P(f"  dispatch budget {BUDGET_S/60:.0f} min; groups are run in priority "
      f"order and skipped if the measured throughput says they no longer fit.")
    P("  cost is estimated work-weighted (sum of training-set sizes), so groups "
      "on bearing subsets are costed correctly.")
    rows, skipped = [], []
    done_work, sweep_wall = 0.0, 0.0
    pool = mp.Pool(WORKERS, initializer=_init, initargs=(bearings, betas))
    try:
        for tag, cfgs, subset in GROUPS:
            names = sorted(bearings) if subset is None else list(subset)
            tasks = [(nm, l, r, v, s) for (l, r, v) in cfgs
                     for nm in names for s in SEEDS]
            work = float(sum(n_tr_by_bearing[nm] for (nm, *_ ) in tasks))
            elapsed = time.time() - t_start
            est = (sweep_wall / done_work * work) if done_work else None
            if est is not None and elapsed + est > BUDGET_S:
                skipped.append(dict(group=tag,
                                    configs=[f"{l}/R{r}/{v}" for l, r, v in cfgs],
                                    est_min=est / 60.0))
                P(f"\n  !! SKIP {tag} — needs ~{est/60:.1f} min, only "
                  f"{(BUDGET_S-elapsed)/60:.1f} min of dispatch budget left")
                continue
            P(f"\n  -- {tag}: {len(cfgs)} config(s) x {len(names)} bearing(s) "
              f"x {len(SEEDS)} seeds = {len(tasks)} runs"
              + (f" (est {est/60:.1f} min)" if est else ""))
            t0 = time.time()
            for res in pool.imap_unordered(_run, tasks, chunksize=1):
                rows.append(res)
            dt = time.time() - t0
            done_work += work
            sweep_wall += dt
            P(f"     done in {dt/60:.1f} min "
              f"(total elapsed {(time.time()-t_start)/60:.1f} min)")
    finally:
        pool.close()
        pool.join()

    df = pd.DataFrame(rows)
    df["arm"] = np.where(df.label == "pwlinear",
                         "pw_" + df.variant + "_R" + df.rmax.map(
                             lambda x: f"{x:.1f}"), df.label)
    fl.save_csv(df, "e6_runs.csv")
    P(f"\n  {len(df)} runs completed, {df.secs.sum()/60:.1f} min of training "
      f"compute, wall {(time.time()-t_start)/60:.1f} min")

    # =====================================================================
    B("E6.6  results: PW-linear vs linear (paired over bearing x seed)")
    base = df[df.label == "linear"].set_index(["bearing", "seed"])
    fish = df[df.label == "fisher"].set_index(["bearing", "seed"])

    def agg(sub):
        """paired improvement of `sub` over the linear arm."""
        out = {}
        for met in ("rmse_label", "rmse_tau"):
            gain, vals, bvals = [], [], []
            for (bn, sd), r in sub.set_index(["bearing", "seed"]).iterrows():
                if (bn, sd) not in base.index:
                    continue
                b0 = float(base.loc[(bn, sd), met])
                v = float(r[met])
                gain.append(fl.improvement(b0, v))
                vals.append(v)
                bvals.append(b0)
            gain = np.asarray(gain, float)
            out[f"{met}_mean"] = float(np.mean(vals)) if vals else np.nan
            out[f"{met}_sd"] = float(np.std(vals)) if vals else np.nan
            out[f"{met}_gain_mean"] = float(np.mean(gain)) if gain.size else np.nan
            out[f"{met}_gain_sd"] = float(np.std(gain)) if gain.size else np.nan
            out[f"{met}_gain_min"] = float(np.min(gain)) if gain.size else np.nan
            out[f"{met}_gain_max"] = float(np.max(gain)) if gain.size else np.nan
            out[f"{met}_gain_ci95"] = (float(1.96 * np.std(gain, ddof=1)
                                             / np.sqrt(gain.size))
                                       if gain.size > 1 else np.nan)
            out[f"{met}_n_better"] = int(np.sum(gain > 0))
            out[f"{met}_n_pairs"] = int(gain.size)
            out[f"{met}_pooled_gain"] = (
                fl.improvement(np.mean(bvals), np.mean(vals)) if vals else np.nan)
            try:
                from scipy import stats
                if gain.size > 2:
                    t, p = stats.ttest_rel(bvals, vals)
                    out[f"{met}_p_ttest"] = float(p)
                    try:
                        out[f"{met}_p_wilcoxon"] = float(
                            stats.wilcoxon(bvals, vals).pvalue)
                    except Exception:
                        out[f"{met}_p_wilcoxon"] = np.nan
            except Exception:
                pass
        return out

    arm_rows = []
    for arm in sorted(df.arm.unique()):
        sub = df[df.arm == arm]
        r = dict(arm=arm, label=sub.label.iloc[0], variant=sub.variant.iloc[0],
                 rmax=float(sub.rmax.iloc[0]) if np.isfinite(sub.rmax.iloc[0])
                 else np.nan, n_runs=len(sub),
                 n_bearings=int(sub.bearing.nunique()),
                 rmse_own_target=float(sub.rmse_own_target.mean()))
        r.update(agg(sub))
        arm_rows.append(r)
    df_arm = pd.DataFrame(arm_rows).sort_values(
        ["label", "variant", "rmax"], na_position="first")
    fl.save_csv(df_arm, "e6_arm_summary.csv")

    P(f"  {'arm':<18} {'n':>3} | {'rmse_label':>10} {'gain%':>8} {'sd':>6} "
      f"{'p':>7} | {'rmse_tau':>9} {'gain%':>8} {'sd':>6} {'p':>7} | win/n")
    P("  (gain% = mean over paired bearing x seed runs of the % RMSE reduction "
      "vs the linear label; p = paired t-test)")
    for _, r in df_arm.iterrows():
        pl = r.get("rmse_label_p_ttest", np.nan)
        pt = r.get("rmse_tau_p_ttest", np.nan)
        P(f"  {r['arm']:<18} {int(r['n_runs']):>3} | "
          f"{r['rmse_label_mean']:>10.4f} {r['rmse_label_gain_mean']:>+8.2f} "
          f"{r['rmse_label_gain_sd']:>6.2f} "
          f"{(f'{pl:.3f}' if np.isfinite(pl) else '-'):>7} | "
          f"{r['rmse_tau_mean']:>9.4f} {r['rmse_tau_gain_mean']:>+8.2f} "
          f"{r['rmse_tau_gain_sd']:>6.2f} "
          f"{(f'{pt:.3f}' if np.isfinite(pt) else '-'):>7} | "
          f"{int(r['rmse_tau_n_better'])}/{int(r['rmse_tau_n_pairs'])}")

    # per-bearing table at the manuscript setting
    P("\n  per-bearing detail at the manuscript setting "
      f"(pwlinear 'paper', Rmax={RMAX_PAPER_MS}):")
    pb_rows = []
    ms = df[(df.label == "pwlinear") & (df.variant == "paper")
            & (np.isclose(df.rmax, RMAX_PAPER_MS))]
    for bn in sorted(bearings):
        for met in ("rmse_label", "rmse_tau"):
            if bn not in base.index.get_level_values(0):
                continue
            b0 = base.xs(bn, level="bearing")[met]
            v = ms[ms.bearing == bn][met]
            if len(v) == 0:
                continue
            fv = (float(np.mean(fish.xs(bn, level="bearing")[met]))
                  if bn in fish.index.get_level_values(0) else np.nan)
            pb_rows.append(dict(bearing=bn, metric=met, linear=float(np.mean(b0)),
                                pwlinear=float(np.mean(v)),
                                gain_pct=fl.improvement(np.mean(b0), np.mean(v)),
                                fisher=fv))
    df_pb = pd.DataFrame(pb_rows)
    if len(df_pb):
        df_pb["fisher_gain_pct"] = [
            fl.improvement(r.linear, r.fisher) if np.isfinite(r.fisher) else np.nan
            for r in df_pb.itertuples()]
        fl.save_csv(df_pb, "e6_per_bearing_rmax08.csv")
        P(f"  {'bearing':<12} {'metric':<11} {'linear':>8} {'pwlin':>8} "
          f"{'gain%':>8} {'fisher':>8} {'fisher gain%':>13}")
        for r in df_pb.itertuples():
            P(f"  {r.bearing:<12} {r.metric:<11} {r.linear:>8.4f} "
              f"{r.pwlinear:>8.4f} {r.gain_pct:>+8.2f} {r.fisher:>8.4f} "
              f"{r.fisher_gain_pct:>+13.2f}")

    # crossover
    B("E6.7  crossover: at which Rmax does PW-linear start to differ?")
    pw_p = df_arm[(df_arm.label == "pwlinear") & (df_arm.variant == "paper")]
    P(f"  {'Rmax':>5} {'|gain| rmse_label':>18} {'|gain| rmse_tau':>16} "
      f"{'predicted (J)':>14} {'measurably different?':>22}")
    cross = None
    for _, r in pw_p.sort_values("rmax", ascending=False).iterrows():
        gl, gt = r["rmse_label_gain_mean"], r["rmse_tau_gain_mean"]
        sd = r["rmse_tau_gain_sd"]
        diff = abs(gt) > 2.0 * (sd / max(np.sqrt(r["rmse_tau_n_pairs"]), 1)) and abs(gt) > 1.0
        predicted = "0.00 (identical)" if r["rmax"] >= 0.3 else "-inf (flat in window)"
        P(f"  {r['rmax']:>5.1f} {gl:>+18.2f} {gt:>+16.2f} {predicted:>14} "
          f"{str(bool(diff)):>22}")
        if diff and cross is None:
            cross = float(r["rmax"])
    P(f"\n  first Rmax (scanning downwards) at which the change is measurable: "
      f"{cross if cross is not None else 'none in the swept range'}")
    if len(ms_arm_ref := df_arm[(df_arm.label == "pwlinear")
                                & (df_arm.variant == "paper")
                                & np.isclose(df_arm.rmax, RMAX_PAPER_MS)]):
        r = ms_arm_ref.iloc[0]
        for met in ("rmse_label", "rmse_tau"):
            g, ci = r[f"{met}_gain_mean"], r[f"{met}_gain_ci95"]
            P(f"  manuscript setting, {met}: gain = {g:+.2f}% "
              f"(95% CI {g-ci:+.2f} .. {g+ci:+.2f}%, n={int(r[f'{met}_n_pairs'])}); "
              f"claim '<= 0.3%' is "
              f"{'consistent in magnitude' if abs(g) <= 1.0 else 'NOT consistent'}"
              f"; sign is {'positive' if g > 0 else 'NEGATIVE (worse than linear)'}")
    fish_row = df_arm[df_arm.label == "fisher"]
    if len(fish_row):
        fr = fish_row.iloc[0]
        P(f"  Fisher reference arm: rmse_label {fr['rmse_label_mean']:.4f} "
          f"({fr['rmse_label_gain_mean']:+.2f}%), rmse_tau "
          f"{fr['rmse_tau_mean']:.4f} ({fr['rmse_tau_gain_mean']:+.2f}%)")
        best_pw = pw_p.loc[pw_p.rmse_tau_gain_mean.idxmax()] if len(pw_p) else None
        if best_pw is not None:
            P(f"  best PW-linear over the whole sweep: Rmax="
              f"{best_pw['rmax']:.1f} with rmse_tau gain "
              f"{best_pw['rmse_tau_gain_mean']:+.2f}% — "
              f"{'still far from' if best_pw['rmse_tau_gain_mean'] < 0.5*fr['rmse_tau_gain_mean'] else 'comparable to'}"
              f" the Fisher label's {fr['rmse_tau_gain_mean']:+.2f}%")

    # boundary-condition isolation
    B("E6.8  mechanism isolation: 'paper' (g(0)=Rmax) vs 'code' (g(0)=1)")
    P("  Both variants are flat on the SAME set tau < 1-Rmax and are at the SAME")
    P("  L1/L2 distance from the linear label; they differ only in the level of")
    P("  the flat segment, i.e. in whether g(0) = 1.  Any difference between them")
    P("  is therefore a pure boundary-condition effect.")
    bc_rows = []
    for rmax in sorted(set(df[df.variant == "code"].rmax.dropna().unique()),
                       reverse=True):
        A = df[(df.variant == "paper") & np.isclose(df.rmax, rmax)]
        C = df[(df.variant == "code") & np.isclose(df.rmax, rmax)]
        if not len(A) or not len(C):
            continue
        shared = sorted(set(A.bearing) & set(C.bearing))
        A, C = A[A.bearing.isin(shared)], C[C.bearing.isin(shared)]
        L = df[(df.label == "linear") & df.bearing.isin(shared)]
        P(f"\n  Rmax={rmax:.1f}   (restricted to the {len(shared)} bearings run "
          f"in both arms: {shared})")
        row = dict(rmax=rmax, n_bearings=len(shared), bearings=";".join(shared))
        for met in ("rmse_label", "rmse_tau"):
            la, lc, ll = A[met].mean(), C[met].mean(), L[met].mean()
            row[f"{met}_linear"] = float(ll)
            row[f"{met}_paper"] = float(la)
            row[f"{met}_code"] = float(lc)
            row[f"{met}_gain_paper_pct"] = fl.improvement(ll, la)
            row[f"{met}_gain_code_pct"] = fl.improvement(ll, lc)
            row[f"{met}_boundary_effect"] = float(la - lc)
            P(f"     {met:<11}: linear {ll:.4f} | paper g(0)={rmax:.2f} {la:.4f} "
              f"({fl.improvement(ll, la):+.2f}%) | code g(0)=1.00 {lc:.4f} "
              f"({fl.improvement(ll, lc):+.2f}%) | boundary effect "
              f"{la - lc:+.4f} ({fl.improvement(lc, la):+.2f}% worse)")
        bc_rows.append(row)
    if bc_rows:
        fl.save_csv(pd.DataFrame(bc_rows), "e6_boundary_effect.csv")

    # =====================================================================
    B("E6.9  figure")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        # (a) label curves
        a0 = ax[0, 0]
        a0.axvspan(0.70, 1.0, color="0.88", zorder=0)
        a0.plot(tau, lin, "k-", lw=2, label="linear")
        for rm, ls in ((0.8, "--"), (0.2, ":")):
            a0.plot(tau, fl.pw_linear(tau, rmax=rm, variant="paper"), ls,
                    color="tab:blue", lw=1.8, label=f"pw 'paper' Rmax={rm}")
            a0.plot(tau, fl.pw_linear(tau, rmax=rm, variant="code"), ls,
                    color="tab:orange", lw=1.8, label=f"pw 'code' Rmax={rm}")
        for cond, col in zip(sorted(cond_beta), ("tab:red", "tab:green", "tab:purple")):
            a0.plot(tau, fl.fisher_label(fl.y_power, tau, beta=cond_beta[cond]),
                    "-", color=col, lw=1.4,
                    label=f"Fisher $g^*$, $\\beta$={cond_beta[cond]:.2f}")
        a0.set_xlabel(r"$\tau$")
        a0.set_ylabel("label")
        a0.set_title("(a) label geometry (grey = test window)")
        a0.legend(fontsize=6, ncol=2)

        # (b) distance + information mass
        a1 = ax[0, 1]
        gp = df_geo[df_geo.variant == "paper"].sort_values("rmax")
        a1.plot(gp.rmax, gp.L2_full, "o-", label=r"$L_2$ dist. to linear (full)")
        a1.plot(gp.rmax, gp.L2_train, "s-", label=r"$L_2$ (train, $\tau\leq0.7$)")
        a1.plot(gp.rmax, np.maximum(gp.L2_test, 1e-18), "^-",
                label=r"$L_2$ (test, $\tau>0.7$)")
        for cond, mk in zip(sorted(cond_beta), ("v", "d", "P")):
            s = df_im[df_im.cond == cond].sort_values("rmax")
            a1.plot(s.rmax, np.maximum(s.I_share, 1e-18), mk + "--",
                    label=f"Fisher-info share of clipped set, $\\beta$={s.beta.iloc[0]:.2f}")
        a1.set_yscale("log")
        a1.set_ylim(1e-18, 10)
        a1.set_xlabel(r"$R_{max}$")
        a1.set_title("(b) the clipped region is large in $L_2$, empty in information")
        a1.legend(fontsize=6)

        # (c) rmse_tau vs Rmax
        a2 = ax[1, 0]
        pwp = df_arm[(df_arm.label == "pwlinear") & (df_arm.variant == "paper")
                     ].sort_values("rmax")
        a2.errorbar(pwp.rmax, pwp.rmse_tau_mean, yerr=pwp.rmse_tau_sd, fmt="o-",
                    color="tab:blue", capsize=3, label="pwlinear 'paper'")
        pwc = df_arm[(df_arm.label == "pwlinear") & (df_arm.variant == "code")
                     ].sort_values("rmax")
        if len(pwc):
            a2.errorbar(pwc.rmax, pwc.rmse_tau_mean, yerr=pwc.rmse_tau_sd,
                        fmt="s--", color="tab:orange", capsize=3,
                        label=f"pwlinear 'code' ({int(pwc.n_bearings.iloc[0])}-bearing subset)")
        if len(base):
            a2.axhline(df[df.label == "linear"].rmse_tau.mean(), color="k",
                       label="linear")
        if len(fish_row):
            a2.axhline(df[df.label == "fisher"].rmse_tau.mean(), color="tab:red",
                       ls="--", label="Fisher $g^*$")
        a2.set_xlabel(r"$R_{max}$")
        a2.set_ylabel(r"RMSE in $\tau$ (label-invariant)")
        a2.set_title(f"(c) fair metric, {ARCH.upper()}, mean$\\pm$sd of "
                     f"{len(SEEDS)} seeds x 6 bearings")
        a2.legend(fontsize=7)

        # (d) gains
        a3 = ax[1, 1]
        a3.axhline(0, color="k", lw=0.8)
        a3.errorbar(pwp.rmax, pwp.rmse_label_gain_mean,
                    yerr=pwp.rmse_label_gain_sd, fmt="o-", capsize=3,
                    label="gain, rmse_label (paper's metric)")
        a3.errorbar(pwp.rmax, pwp.rmse_tau_gain_mean, yerr=pwp.rmse_tau_gain_sd,
                    fmt="s-", capsize=3, label=r"gain, rmse_$\tau$ (fair)")
        if len(fish_row):
            a3.axhline(fish_row.iloc[0]["rmse_tau_gain_mean"], color="tab:red",
                       ls="--", label=r"Fisher gain, rmse_$\tau$")
        a3.axhline(0.3, color="tab:green", ls=":",
                   label='manuscript claim "$\\leq$0.3%"')
        a3.set_xlabel(r"$R_{max}$")
        a3.set_ylabel("improvement over linear [%]")
        a3.set_title("(d) PW-linear buys nothing at any $R_{max}$")
        a3.legend(fontsize=7)

        fig.tight_layout()
        fp = os.path.join(fl.FIG_DIR, "e6_pwlinear.pdf")
        fig.savefig(fp)
        plt.close(fig)
        P(f"  figure -> {fp}")
    except Exception as e:  # pragma: no cover
        P(f"  !! figure failed: {e}")

    # =====================================================================
    B("E6.10  summary")
    ms_arm = df_arm[(df_arm.label == "pwlinear") & (df_arm.variant == "paper")
                    & np.isclose(df_arm.rmax, RMAX_PAPER_MS)]
    summary = dict(
        experiment="E6",
        reviewer_comment="R2-4",
        config=dict(arch=ARCH, epochs=EPOCHS, seeds=SEEDS, split=SPLIT,
                    rmax_grid=RMAX_GRID, bearings=sorted(bearings),
                    beta_per_condition=cond_beta, workers=WORKERS,
                    threads=THREADS),
        skipped_groups=skipped,
        n_runs=int(len(df)),
        runtime_min=(time.time() - t_start) / 60.0,
        manuscript_setting=(ms_arm.iloc[0].to_dict() if len(ms_arm) else None),
        fisher=(fish_row.iloc[0].to_dict() if len(fish_row) else None),
        crossover_rmax=cross,
    )
    fl.save_json(summary, "e6_summary.json")
    with open(os.path.join(fl.RESULT_DIR, "e6_run.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(log))
    P(f"  wall clock {(time.time()-t_start)/60:.1f} min")
    if skipped:
        P(f"  SKIPPED for budget: {skipped}")
    P("  results/e6_*.csv, results/e6_summary.json, figures/e6_pwlinear.pdf")


if __name__ == "__main__":
    mp.freeze_support()
    main()
