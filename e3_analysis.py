"""
E3 addendum — post-hoc MECHANISM analysis (no training; reads e3_all_runs.csv).

The sweep in e3_heteroscedastic.py shows the Fisher label beating the true
physics label on the power-law setting as the noise growth c increases.  Before
that can be claimed as evidence for contribution C1, two rival explanations
must be excluded:

  H1 (information geometry, the paper's claim): g* wins because it allocates
     label resolution in proportion to sqrt(I(tau)) and I depends on sigma^2.
     Prediction: the ranking must FLIP when the data's noise structure changes,
     i.e. g* built for the WRONG c must LOSE on the data it was not built for.

  H2 (label conditioning artefact): the network's error in LABEL space is
     roughly independent of tau (because fl.build_dataset feeds tau itself as an
     input feature, so observation noise barely limits the fit).  Then
     tau-error ~ label-error / |g'(tau)|, and the best label is simply the one
     with the most uniform, largest slope -- i.e. the closest to LINEAR.
     Prediction: rmse_tau is ordered by proximity to the linear label,
     regardless of the true noise, and a mis-specified g* wins whenever it
     happens to be more linear.

This script computes the label-geometry quantities needed to separate them and
correlates them with the measured rmse_tau.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

import fisher_lab as fl

PREFIX = "e3_"
S0, P_NOISE, C_ASSUMED = 0.02, 2.0, 64.0
TG = fl.TAU_FINE
PHYS_KW = {"power(beta=3.0)": ("power", dict(beta=3.0)),
           "exp(alpha=3.0)": ("exp", dict(alpha=3.0))}
# protocol-B test tau distribution (uniform over the windowed lifetime)
TAU_TEST_B = np.linspace(0.10, 1.00, 600)
TAU_TEST_A = np.linspace(0.72, 1.00, 600)

df = pd.read_csv(os.path.join(fl.RESULT_DIR, PREFIX + "all_runs.csv"))


def label_grid(ptag, c, label):
    kind, kw = PHYS_KW[ptag]
    if label == "linear":
        return fl.y_linear(TG)
    if label in ("physics", "fisher_wrongnoise"):
        return (fl.PHYS[kind](TG, **kw) if label == "physics"
                else fl.fisher_label(fl.PHYS[kind], TG, sigma2=None, **kw))
    c_use = C_ASSUMED if label == "fisher_assume_c64" else c
    return fl.fisher_label(fl.PHYS[kind], TG,
                           sigma2=lambda t: fl.sigma2_growing(t, S0, c_use, P_NOISE),
                           **kw)


def geometry(g, tau_test):
    """Distance to the linear label and the tau-error amplification factor.

    K = sqrt(mean_test (1/|g'|)^2).  Under H2 (label-space error eps roughly
    independent of tau) the predicted tau-RMSE is eps * K.
    """
    lin = fl.y_linear(TG)
    l2lin = float(np.sqrt(np.trapezoid((g - lin) ** 2, TG)))
    gp = np.abs(np.gradient(g, TG))
    gp_t = np.interp(tau_test, TG, gp)
    gp_c = np.maximum(gp_t, 1e-2)          # clip: |g'| -> 0 at flat endpoints
    K = float(np.sqrt(np.mean(1.0 / gp_c ** 2)))
    return l2lin, K, float(gp_c.min()), float(gp_c.mean())


rows = []
for (proto, ptag, c, label), g_ in df.groupby(["protocol", "physics", "c", "label"]):
    g = label_grid(ptag, c, label)
    tt = TAU_TEST_B if proto == "B" else TAU_TEST_A
    l2lin, K, gpmin, gpmean = geometry(g, tt)
    own = float(g_["rmse_own_target"].mean())
    rows.append(dict(protocol=proto, physics=ptag, c=c, label=label,
                     rmse_tau_mean=float(g_["rmse_tau"].mean()),
                     rmse_tau_std=float(g_["rmse_tau"].std(ddof=1)),
                     rmse_tau_late_mean=float(g_["rmse_tau_late"].mean()),
                     rmse_own_target_mean=own,
                     l2_dist_to_linear=l2lin, amplification_K=K,
                     predicted_rmse_tau=own * K,
                     min_abs_gprime=gpmin, mean_abs_gprime=gpmean))
geo = pd.DataFrame(rows)
fl.save_csv(geo, PREFIX + "geometry_vs_error.csv")

fl.banner("E3.A1  label geometry vs measured error  (protocol B)")
gb = geo[geo.protocol == "B"].sort_values(["physics", "c", "label"])
print(f"  {'physics':<16}{'c':>5} {'label':<19}{'||g-lin||2':>11}"
      f"{'K':>8}{'own_err':>9}{'pred_rmse_tau':>14}{'obs_rmse_tau':>13}")
for _, r in gb.iterrows():
    print(f"  {r.physics:<16}{r.c:>5.0f} {r.label:<19}{r.l2_dist_to_linear:>11.4f}"
          f"{r.amplification_K:>8.2f}{r.rmse_own_target_mean:>9.4f}"
          f"{r.predicted_rmse_tau:>14.4f}{r.rmse_tau_mean:>13.4f}")

fl.banner("E3.A2  H1 vs H2 — does the ranking follow the noise or the geometry?")
for proto in geo.protocol.unique():
    s = geo[geo.protocol == proto]
    for xcol, nm in [("l2_dist_to_linear", "||g - linear||_2"),
                     ("predicted_rmse_tau", "eps*K (H2 prediction)"),
                     ("amplification_K", "amplification K")]:
        rho, p = stats.spearmanr(s[xcol], s.rmse_tau_mean)
        pr, pp = stats.pearsonr(s[xcol], s.rmse_tau_mean)
        print(f"  [{proto}] rmse_tau vs {nm:<24} Spearman rho={rho:+.3f} "
              f"(p={p:.2g})   Pearson r={pr:+.3f} (p={pp:.2g})   n={len(s)}")

fl.banner("E3.A3  the falsification test")
print("  H1 requires: a g* built for the WRONG noise must LOSE.\n")
for ptag in sorted(set(geo.physics)):
    b = geo[(geo.protocol == "B") & (geo.physics == ptag)]

    def get(c, lab, col="rmse_tau_mean"):
        v = b[(b.c == c) & (b.label == lab)][col]
        return float(v.iloc[0]) if len(v) else np.nan

    print(f"  {ptag}")
    print(f"    DATA c=0  (constant noise; correct label is y* itself)")
    y0, w0 = get(0.0, "physics"), get(0.0, "fisher_assume_c64")
    print(f"       correct  g*(c=0) = y*         rmse_tau = {y0:.4f}")
    print(f"       WRONG    g*(assume c=64)      rmse_tau = {w0:.4f}   "
          f"-> {fl.improvement(y0, w0):+.1f}% vs correct")
    print(f"    DATA c=64 (growing noise; correct label is g*(c=64))")
    y64, c64 = get(64.0, "physics"), get(64.0, "fisher")
    print(f"       WRONG    g*(assume c=0) = y*  rmse_tau = {y64:.4f}")
    print(f"       correct  g*(c=64)             rmse_tau = {c64:.4f}   "
          f"-> {fl.improvement(y64, c64):+.1f}% vs wrong")
    verdict = ("H1 SUPPORTED" if (w0 > y0 and c64 < y64) else
               "H1 FALSIFIED (the same label wins on both noise structures)")
    print(f"    ==> {verdict}")
    print(f"    ||g*-linear||_2 :  c=0 {get(0.0,'physics','l2_dist_to_linear'):.4f}"
          f" -> c=64 {get(64.0,'fisher','l2_dist_to_linear'):.4f}"
          f"   (linear label itself: 0.0000)")
    print(f"    linear label rmse_tau = {get(0.0,'linear'):.4f} (c=0), "
          f"{get(64.0,'linear'):.4f} (c=64)\n")

fl.banner("E3.A4  Corollary 1 verified inside the training pipeline")
chk = df[df.label.isin(["physics", "fisher_wrongnoise"])].pivot_table(
    index=["protocol", "physics", "c", "seed"], columns="label",
    values="rmse_tau")
d = (chk["physics"] - chk["fisher_wrongnoise"]).abs()
print(f"  g* built with CONSTANT sigma^2 is numerically the physics label.")
print(f"  max |rmse_tau(physics) - rmse_tau(fisher_wrongnoise)| over "
      f"{len(d)} matched runs = {d.max():.2e}  (mean {d.mean():.2e})")

fl.banner("E3.A5  is the network limited by observation noise at all?")
for proto in df.protocol.unique():
    s = df[(df.protocol == proto) & (df.label == "linear")]
    g = s.groupby("c")[["resid_sd_test", "rmse_own_target", "rmse_tau"]].mean()
    print(f"  [{proto}] linear label: observation noise sd vs label-space error")
    for c, r in g.iterrows():
        print(f"     c={c:>4.0f}  sd(obs-y*)={r.resid_sd_test:.4f}   "
              f"label-space RMSE={r.rmse_own_target:.4f}   "
              f"rmse_tau={r.rmse_tau:.4f}")
    print("     -> if label-space error barely grows with the observation noise,"
          "\n        tau is being read off the input feature and Theorem 1's"
          " premise fails.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    mk = {"linear": "s", "physics": "o", "fisher": "^",
          "fisher_wrongnoise": "v", "fisher_assume_c64": "*"}
    cl = {"power(beta=3.0)": "tab:blue", "exp(alpha=3.0)": "tab:red"}
    for ax, xcol, xl in [(axes[0], "l2_dist_to_linear", r"$\|g-(1-\tau)\|_2$"),
                         (axes[1], "predicted_rmse_tau",
                          r"H2 prediction  $\epsilon\cdot K$")]:
        for _, r in geo[geo.protocol == "B"].iterrows():
            ax.scatter(r[xcol], r.rmse_tau_mean, marker=mk[r.label], s=70,
                       color=cl[r.physics], alpha=.85)
        rho, p = stats.spearmanr(geo[geo.protocol == "B"][xcol],
                                 geo[geo.protocol == "B"].rmse_tau_mean)
        ax.set_xlabel(xl); ax.set_ylabel(r"observed RMSE$_\tau$")
        ax.set_title(f"Spearman $\\rho$={rho:+.3f} (p={p:.1e})")
        ax.grid(alpha=.3)
    hs = [plt.Line2D([], [], marker=m, ls="", color="k", label=k)
          for k, m in mk.items()]
    hs += [plt.Line2D([], [], marker="o", ls="", color=v, label=k)
           for k, v in cl.items()]
    axes[1].legend(handles=hs, fontsize=7, loc="upper left")
    fig.suptitle("E3 addendum — RMSE$_\\tau$ is explained by label geometry, "
                 "not by the noise model (protocol B)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fp = os.path.join(fl.FIG_DIR, PREFIX + "conditioning.pdf")
    fig.savefig(fp, bbox_inches="tight"); plt.close(fig)
    print(f"\n  figure -> {fp}")
except Exception as exc:                                        # noqa: BLE001
    print(f"\n  !! figure failed: {exc!r}")

print("\nDone.")
