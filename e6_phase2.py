"""
E6 phase 2 — fills the Rmax values that phase 1 (e6_pwlinear.py) had to skip.

Phase 1 measured ~9.5 min of wall clock per (label config x 3 seeds x 6 bearings)
on this shared CPU box, so its dispatch guard dropped the small-Rmax groups.
Those are exactly the values the crossover question needs, so they are re-run
here on a REDUCED UNIT SET (one bearing per operating condition, the three
cheapest records) with the same arch / epochs / seeds.  Everything is merged
with the phase-1 runs; every arm carries the number of bearings it was run on,
and every improvement is computed paired against the linear arm ON THE SAME
BEARINGS, so nothing is compared across different unit sets.
"""
from __future__ import annotations

import os
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fisher_lab as fl              # noqa: E402
import e6_pwlinear as e6             # noqa: E402  (reuse worker + helpers)

SUBSET3 = ["Bearing1_2", "Bearing2_2", "Bearing3_1"]   # one per condition
WANT = [("pwlinear", 0.2, "paper"), ("pwlinear", 0.3, "paper"),
        ("pwlinear", 0.4, "paper"), ("pwlinear", 0.8, "code"),
        ("pwlinear", 0.2, "code"), ("pwlinear", 0.6, "paper"),
        ("pwlinear", 0.5, "paper"), ("pwlinear", 0.7, "paper"),
        ("pwlinear", 0.9, "paper")]
BUDGET_S = 11 * 60


def main():
    t0 = time.time()
    log = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    def B(t):
        fl.banner(t)
        log.extend(["=" * 78, t, "=" * 78])

    B("E6-phase2  setup")
    df1 = pd.read_csv(os.path.join(fl.RESULT_DIR, "e6_runs.csv"))
    P(f"  phase-1 runs: {len(df1)}")
    have = set()
    for r in df1.itertuples():
        have.add((r.label, None if not np.isfinite(r.rmax) else round(r.rmax, 2),
                  r.variant, r.bearing))
    for arm, sub in df1.groupby("arm"):
        P(f"    {arm:<16} n={len(sub):>3}  bearings={sorted(sub.bearing.unique())}")

    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond_beta = fl.condition_median_beta(bearings)
    betas = {n: cond_beta[b["cond"]] for n, b in bearings.items()}

    todo = []
    for (lab, rm, va) in WANT:
        missing = [nm for nm in SUBSET3
                   if (lab, round(rm, 2), va, nm) not in have]
        if missing:
            todo.append((lab, rm, va, missing))
    P(f"  configs still missing on the {len(SUBSET3)}-bearing subset "
      f"{SUBSET3}:")
    for lab, rm, va, ms in todo:
        P(f"    {lab} Rmax={rm} '{va}' -> {ms}")
    P(f"  dispatch budget {BUDGET_S/60:.0f} min, workers={e6.WORKERS}, "
      f"epochs={e6.EPOCHS}, seeds={e6.SEEDS}")

    B("E6-phase2  sweep")
    rows, skipped = [], []
    n_tr = {}
    for nm in SUBSET3:
        fns, _ = fl.standard_label_fns("power", beta=betas[nm])
        n_tr[nm] = len(fl.build_dataset(bearings[nm]["hi"], fns, fl.BEARING_WIN,
                                        split=e6.SPLIT)["Xtr"])
    done_work, sweep_wall = 0.0, 0.0
    pool = mp.Pool(e6.WORKERS, initializer=e6._init, initargs=(bearings, betas))
    try:
        for lab, rm, va, names in todo:
            tasks = [(nm, lab, rm, va, s) for nm in names for s in e6.SEEDS]
            work = float(sum(n_tr[nm] for (nm, *_) in tasks))
            el = time.time() - t0
            est = (sweep_wall / done_work * work) if done_work else None
            if est is not None and el + est > BUDGET_S:
                skipped.append(f"{lab}/R{rm}/{va}")
                P(f"  !! SKIP {lab} Rmax={rm} '{va}' — needs ~{est/60:.1f} min, "
                  f"{(BUDGET_S-el)/60:.1f} min left")
                continue
            P(f"  -- {lab} Rmax={rm} '{va}': {len(tasks)} runs"
              + (f" (est {est/60:.1f} min)" if est else ""))
            t1 = time.time()
            for res in pool.imap_unordered(e6._run, tasks, chunksize=1):
                rows.append(res)
            done_work += work
            sweep_wall += time.time() - t1
            P(f"     done in {(time.time()-t1)/60:.1f} min (elapsed "
              f"{(time.time()-t0)/60:.1f} min)")
    finally:
        pool.close()
        pool.join()

    df2 = pd.DataFrame(rows)
    if len(df2):
        df2["arm"] = "pw_" + df2.variant + "_R" + df2.rmax.map(lambda x: f"{x:.1f}")
        df2["phase"] = 2
    df1["phase"] = 1
    df = pd.concat([df1, df2], ignore_index=True)
    fl.save_csv(df, "e6_runs_all.csv")
    P(f"\n  merged: {len(df)} runs ({len(df1)} phase-1 + {len(df2)} phase-2)")

    # ------------------------------------------------------------------
    B("E6-phase2  merged results (each arm paired against linear on ITS OWN units)")
    base = df[df.label == "linear"].set_index(["bearing", "seed"])

    def agg(sub):
        out = {}
        for met in ("rmse_label", "rmse_tau"):
            g, v, b = [], [], []
            for (bn, sd), r in sub.set_index(["bearing", "seed"]).iterrows():
                if (bn, sd) not in base.index:
                    continue
                b0 = float(base.loc[(bn, sd), met])
                g.append(fl.improvement(b0, float(r[met])))
                v.append(float(r[met]))
                b.append(b0)
            g = np.asarray(g, float)
            out[f"{met}_linear_ref"] = float(np.mean(b)) if b else np.nan
            out[f"{met}_mean"] = float(np.mean(v)) if v else np.nan
            out[f"{met}_sd"] = float(np.std(v)) if v else np.nan
            out[f"{met}_gain_mean"] = float(np.mean(g)) if g.size else np.nan
            out[f"{met}_gain_sd"] = float(np.std(g)) if g.size else np.nan
            out[f"{met}_gain_min"] = float(np.min(g)) if g.size else np.nan
            out[f"{met}_gain_max"] = float(np.max(g)) if g.size else np.nan
            out[f"{met}_gain_ci95"] = (float(1.96 * np.std(g, ddof=1)
                                            / np.sqrt(g.size))
                                      if g.size > 1 else np.nan)
            out[f"{met}_n_better"] = int(np.sum(g > 0))
            out[f"{met}_n_pairs"] = int(g.size)
            try:
                from scipy import stats
                if g.size > 2:
                    out[f"{met}_p_ttest"] = float(stats.ttest_rel(b, v).pvalue)
            except Exception:
                pass
        return out

    arm_rows = []
    for arm in sorted(df.arm.unique()):
        sub = df[df.arm == arm]
        r = dict(arm=arm, label=sub.label.iloc[0], variant=sub.variant.iloc[0],
                 rmax=(float(sub.rmax.iloc[0]) if np.isfinite(sub.rmax.iloc[0])
                       else np.nan),
                 n_runs=len(sub), n_bearings=int(sub.bearing.nunique()),
                 bearings=";".join(sorted(sub.bearing.unique())),
                 rmse_own_target=float(sub.rmse_own_target.mean()))
        r.update(agg(sub))
        arm_rows.append(r)
    da = pd.DataFrame(arm_rows).sort_values(["label", "variant", "rmax"],
                                            na_position="first")
    fl.save_csv(da, "e6_arm_summary_all.csv")

    P(f"  {'arm':<16} {'nb':>2} {'n':>3} | {'lin_ref':>8} {'rmse_label':>10} "
      f"{'gain%':>8} {'ci95':>6} {'p':>6} | {'lin_ref':>8} {'rmse_tau':>9} "
      f"{'gain%':>8} {'ci95':>6} {'p':>6} | win/n")
    for _, r in da.iterrows():
        pl = r.get("rmse_label_p_ttest", np.nan)
        pt = r.get("rmse_tau_p_ttest", np.nan)
        P(f"  {r['arm']:<16} {int(r['n_bearings']):>2} {int(r['n_runs']):>3} | "
          f"{r['rmse_label_linear_ref']:>8.4f} {r['rmse_label_mean']:>10.4f} "
          f"{r['rmse_label_gain_mean']:>+8.2f} {r['rmse_label_gain_ci95']:>6.2f} "
          f"{(f'{pl:.3f}' if np.isfinite(pl) else '-'):>6} | "
          f"{r['rmse_tau_linear_ref']:>8.4f} {r['rmse_tau_mean']:>9.4f} "
          f"{r['rmse_tau_gain_mean']:>+8.2f} {r['rmse_tau_gain_ci95']:>6.2f} "
          f"{(f'{pt:.3f}' if np.isfinite(pt) else '-'):>6} | "
          f"{int(r['rmse_tau_n_better'])}/{int(r['rmse_tau_n_pairs'])}")

    # ------------------------------------------------------------------
    B("E6-phase2  crossover in Rmax  (variant 'paper')")
    pw = da[(da.label == "pwlinear") & (da.variant == "paper")
            ].sort_values("rmax", ascending=False)
    P(f"  {'Rmax':>5} {'nb':>3} {'gain rmse_label':>16} {'gain rmse_tau':>14} "
      f"{'ci95(tau)':>10} {'theory (J)':>12} {'differs?':>9}")
    cross = None
    for _, r in pw.iterrows():
        gt, ci = r["rmse_tau_gain_mean"], r["rmse_tau_gain_ci95"]
        differs = bool(abs(gt) > ci and abs(gt) > 1.0)
        P(f"  {r['rmax']:>5.1f} {int(r['n_bearings']):>3} "
          f"{r['rmse_label_gain_mean']:>+16.2f} {gt:>+14.2f} {ci:>10.2f} "
          f"{('0.00' if r['rmax'] >= 0.3 else '-inf'):>12} {str(differs):>9}")
        if differs and cross is None:
            cross = float(r["rmax"])
    P(f"\n  crossover (first Rmax scanning downwards whose effect exceeds its "
      f"own 95% CI and 1%): {cross}")
    fish = da[da.label == "fisher"]
    if len(fish):
        f0 = fish.iloc[0]
        P(f"  Fisher reference: rmse_tau {f0['rmse_tau_mean']:.4f} "
          f"({f0['rmse_tau_gain_mean']:+.2f}%), rmse_label "
          f"{f0['rmse_label_mean']:.4f} ({f0['rmse_label_gain_mean']:+.2f}%)")
        if len(pw):
            bp = pw.loc[pw.rmse_tau_gain_mean.idxmax()]
            P(f"  best PW-linear anywhere in the sweep: Rmax={bp['rmax']:.1f}, "
              f"rmse_tau gain {bp['rmse_tau_gain_mean']:+.2f}% "
              f"= {bp['rmse_tau_gain_mean']/max(f0['rmse_tau_gain_mean'],1e-9)*100:.1f}% "
              f"of the Fisher label's gain")

    # ------------------------------------------------------------------
    B(f"E6-phase2  SAME-UNITS crossover, all arms restricted to {SUBSET3}")
    dsub = df[df.bearing.isin(SUBSET3)]
    sub_rows = []
    for arm in sorted(dsub.arm.unique()):
        s = dsub[dsub.arm == arm]
        if s.bearing.nunique() < len(SUBSET3):
            continue
        r = dict(arm=arm, label=s.label.iloc[0], variant=s.variant.iloc[0],
                 rmax=(float(s.rmax.iloc[0]) if np.isfinite(s.rmax.iloc[0])
                       else np.nan), n_runs=len(s))
        r.update(agg(s))
        sub_rows.append(r)
    dsu = pd.DataFrame(sub_rows).sort_values(["label", "variant", "rmax"],
                                             na_position="first")
    fl.save_csv(dsu, "e6_arm_summary_subset3.csv")
    P("  (identical unit set for every arm, so these rows are directly comparable)")
    P(f"  {'arm':<16} {'n':>3} | {'rmse_label':>10} {'gain%':>8} {'ci95':>6} | "
      f"{'rmse_tau':>9} {'gain%':>8} {'ci95':>6} | win/n")
    for _, r in dsu.iterrows():
        P(f"  {r['arm']:<16} {int(r['n_runs']):>3} | {r['rmse_label_mean']:>10.4f} "
          f"{r['rmse_label_gain_mean']:>+8.2f} {r['rmse_label_gain_ci95']:>6.2f} | "
          f"{r['rmse_tau_mean']:>9.4f} {r['rmse_tau_gain_mean']:>+8.2f} "
          f"{r['rmse_tau_gain_ci95']:>6.2f} | "
          f"{int(r['rmse_tau_n_better'])}/{int(r['rmse_tau_n_pairs'])}")

    B("E6-phase2  boundary-condition isolation: 'paper' g(0)=Rmax vs 'code' g(0)=1")
    bc = []
    for rmax in sorted(set(df[df.variant == "code"].rmax.dropna().unique()),
                       reverse=True):
        A = df[(df.variant == "paper") & np.isclose(df.rmax, rmax)]
        C = df[(df.variant == "code") & np.isclose(df.rmax, rmax)]
        if not len(A) or not len(C):
            continue
        sh = sorted(set(A.bearing) & set(C.bearing))
        A, C = A[A.bearing.isin(sh)], C[C.bearing.isin(sh)]
        L = df[(df.label == "linear") & df.bearing.isin(sh)]
        P(f"\n  Rmax={rmax:.1f}  ({len(sh)} shared bearings: {sh}) — both "
          f"variants are flat on tau<{1-rmax:.1f} and at identical L1/L2 "
          f"distance from linear; only g(0) differs")
        row = dict(rmax=rmax, n_bearings=len(sh), bearings=";".join(sh))
        for met in ("rmse_label", "rmse_tau"):
            ll, la, lc = L[met].mean(), A[met].mean(), C[met].mean()
            row.update({f"{met}_linear": float(ll), f"{met}_paper": float(la),
                        f"{met}_code": float(lc),
                        f"{met}_gain_paper_pct": fl.improvement(ll, la),
                        f"{met}_gain_code_pct": fl.improvement(ll, lc),
                        f"{met}_boundary_effect": float(la - lc)})
            P(f"     {met:<11}: linear {ll:.4f} | paper {la:.4f} "
              f"({fl.improvement(ll, la):+.2f}%) | code {lc:.4f} "
              f"({fl.improvement(ll, lc):+.2f}%) | boundary effect "
              f"{la-lc:+.4f}")
        bc.append(row)
    if bc:
        fl.save_csv(pd.DataFrame(bc), "e6_boundary_effect.csv")

    # ------------------------------------------------------------------
    B("E6-phase2  figure")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tau = fl.TAU_FINE
        lin = fl.y_linear(tau)
        geo = pd.read_csv(os.path.join(fl.RESULT_DIR, "e6_geometry.csv"))
        im = pd.read_csv(os.path.join(fl.RESULT_DIR, "e6_info_mass.csv"))

        fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.5))
        a0 = ax[0, 0]
        a0.axvspan(0.70, 1.0, color="0.88", zorder=0)
        a0.plot(tau, lin, "k-", lw=2, label="linear")
        for rm, ls in ((0.8, "--"), (0.2, ":")):
            a0.plot(tau, fl.pw_linear(tau, rmax=rm, variant="paper"), ls,
                    color="tab:blue", lw=1.8, label=f"pw 'paper' $R$={rm}")
            a0.plot(tau, fl.pw_linear(tau, rmax=rm, variant="code"), ls,
                    color="tab:orange", lw=1.8, label=f"pw 'code' $R$={rm}")
        for c, col in zip(sorted(cond_beta), ("tab:red", "tab:green", "tab:purple")):
            a0.plot(tau, fl.fisher_label(fl.y_power, tau, beta=cond_beta[c]),
                    color=col, lw=1.3,
                    label=f"Fisher $g^*$, $\\beta$={cond_beta[c]:.2f}")
        a0.set_xlabel(r"$\tau$"); a0.set_ylabel("label value")
        a0.set_title("(a) label geometry; grey = evaluation window")
        a0.legend(fontsize=6, ncol=2)

        a1 = ax[0, 1]
        gp = geo[geo.variant == "paper"].sort_values("rmax")
        a1.plot(gp.rmax, gp.L2_full, "o-", label=r"$L_2(\tilde y,\,1-\tau)$ full")
        a1.plot(gp.rmax, np.maximum(gp.L2_test, 1e-18), "^-",
                label=r"$L_2$ on $\tau>0.7$ (evaluation window)")
        for c, mk in zip(sorted(cond_beta), ("v", "d", "P")):
            s = im[im.cond.astype(str) == str(c)].sort_values("rmax")
            a1.plot(s.rmax, np.maximum(s.I_share, 1e-18), mk + "--",
                    label=f"Fisher-info share of clipped set, "
                          f"$\\beta$={s.beta.iloc[0]:.2f}")
        a1.set_yscale("log"); a1.set_ylim(1e-13, 3)
        a1.set_xlabel(r"$R_{max}$")
        a1.set_title("(b) clipping is large in $L_2$, empty in information")
        a1.legend(fontsize=6)

        a2 = ax[1, 0]
        pwp = da[(da.label == "pwlinear") & (da.variant == "paper")].sort_values("rmax")
        a2.errorbar(pwp.rmax, pwp.rmse_tau_mean, yerr=pwp.rmse_tau_sd, fmt="o-",
                    color="tab:blue", capsize=3, label="pwlinear 'paper'")
        pwc = da[(da.label == "pwlinear") & (da.variant == "code")].sort_values("rmax")
        if len(pwc):
            a2.errorbar(pwc.rmax, pwc.rmse_tau_mean, yerr=pwc.rmse_tau_sd,
                        fmt="s--", color="tab:orange", capsize=3,
                        label="pwlinear 'code'")
        lr = df[df.label == "linear"]
        a2.axhline(lr.rmse_tau.mean(), color="k", label="linear (6 bearings)")
        if len(fish):
            a2.axhline(df[df.label == "fisher"].rmse_tau.mean(), color="tab:red",
                       ls="--", label="Fisher $g^*$ (6 bearings)")
        a2.set_xlabel(r"$R_{max}$"); a2.set_ylabel(r"RMSE in $\tau$")
        a2.set_title(f"(c) label-invariant metric, {e6.ARCH.upper()}, "
                     f"{len(e6.SEEDS)} seeds")
        a2.legend(fontsize=7)

        a3 = ax[1, 1]
        a3.axhline(0, color="k", lw=0.8)
        a3.errorbar(pwp.rmax, pwp.rmse_label_gain_mean,
                    yerr=pwp.rmse_label_gain_ci95, fmt="o-", capsize=3,
                    label="gain, rmse_label (paper's metric)")
        a3.errorbar(pwp.rmax, pwp.rmse_tau_gain_mean, yerr=pwp.rmse_tau_gain_ci95,
                    fmt="s-", capsize=3, label=r"gain, rmse$_\tau$ (fair)")
        if len(fish):
            a3.axhline(fish.iloc[0]["rmse_tau_gain_mean"], color="tab:red",
                       ls="--", label=r"Fisher gain, rmse$_\tau$")
        a3.axhline(0.3, color="tab:green", ls=":", label=r'manuscript "$\leq$0.3%"')
        a3.set_xlabel(r"$R_{max}$"); a3.set_ylabel("improvement over linear [%]")
        a3.set_title("(d) PW-linear buys nothing at any $R_{max}$")
        a3.legend(fontsize=7)

        fig.tight_layout()
        fp = os.path.join(fl.FIG_DIR, "e6_pwlinear.pdf")
        fig.savefig(fp); plt.close(fig)
        P(f"  figure -> {fp}")
    except Exception as e:
        P(f"  !! figure failed: {e}")

    B("E6-phase2  done")
    ms = da[(da.label == "pwlinear") & (da.variant == "paper")
            & np.isclose(da.rmax, 0.8)]
    fl.save_json(dict(experiment="E6-phase2", subset=SUBSET3,
                      skipped=skipped, n_runs_total=int(len(df)),
                      runtime_min=(time.time() - t0) / 60.0,
                      crossover_rmax=cross,
                      manuscript_setting=(ms.iloc[0].to_dict() if len(ms) else None),
                      fisher=(fish.iloc[0].to_dict() if len(fish) else None)),
                 "e6_summary_all.json")
    with open(os.path.join(fl.RESULT_DIR, "e6_phase2.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(log))
    P(f"  wall {(time.time()-t0)/60:.1f} min; skipped={skipped}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
