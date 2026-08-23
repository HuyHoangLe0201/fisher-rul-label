"""
V19 — the five per-dataset figures promised in the response to R1.4.

Every panel is drawn from a saved result file or recomputed from the harness; nothing is
sketched. Output: figures/fig07_battery_fits.pdf ... fig11_metric_disagreement.pdf
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cmapss as cm
import fisher_lab as fl
import protocol_v2 as pv

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
FIG = fl.FIG_DIR
BLUE, RED, GREEN, GREY = "#4C72B0", "#C44E52", "#55A868", "#888888"


# ---------------------------------------------------------------- Figure 7 ---
def _y_batt(tau, ab, b):
    """Stretched exponential, taking the alpha_b -> 0 limit where the fit reaches it."""
    if ab <= 1e-3 + 1e-9:
        return 1.0 - tau ** b
    return fl.y_battery(tau, ab=ab, b=b)


def fig7():
    """Drawn on the end-of-life-anchored window (protocol_v2), the same signal Table 9 is
    fitted to, with the fitted parameters read from e9_eol_anchored_fits.csv so that the
    figure and the table cannot drift apart."""
    e9 = pd.read_csv(os.path.join(fl.RESULT_DIR, "e9_eol_anchored_fits.csv")) \
        .set_index("cell")
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for a, cell in zip(ax, fl.BATTERY_CELLS):
        soh = np.asarray(pv.eol_anchored_soh(cell), float)
        tau = np.linspace(0, 1, len(soh))
        sub = fl.CELL_KW_SUBMITTED[cell]
        row = e9.loc[cell]
        tss = np.sum((soh - soh.mean()) ** 2)
        r2s = 1 - np.sum((soh - fl.y_battery(tau, **sub)) ** 2) / tss
        a.plot(tau, soh, color="k", lw=1.4, label="measured SoH")
        a.plot(tau, fl.y_battery(tau, **sub), color=RED, ls="--", lw=1.4,
               label=f"in common use ($R^2$={r2s:.2f})")
        a.plot(tau, _y_batt(tau, row["ab_eol"], row["b_eol"]), color=BLUE, lw=1.4,
               label=f"calibrated ($R^2$={row['r2_eol']:.2f})")
        a.set_title(f"{cell}   $b$: {sub['b']:.2f}$\\to${row['b_eol']:.2f}", fontsize=8.5)
        a.set_xlabel(r"$\tau$")
    ax[0].set_ylabel("state of health")
    ax[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("Battery degradation to end of life: two cells keep a knee, two fade "
                 "almost linearly", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig07_battery_fits.pdf", bbox_inches="tight")
    print("  fig07_battery_fits.pdf")


# ---------------------------------------------------------------- Figure 8 ---
def fig8():
    b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    names = sorted(b)
    ratio = pv.calibrate_failure_ratio([b[u]["rms"] for u in names])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for u in names:
        t = np.linspace(0, 1, len(b[u]["rms"]))
        ax[0].plot(t, fl.monotone_hi(b[u]["rms"]), lw=1.1, label=u)
        ax[1].plot(t, pv.deployable_hi(b[u]["rms"], ratio), lw=1.1)
    ax[0].set_title("original: normalised by each unit's own failure value", fontsize=8.5)
    ax[1].set_title(f"leak-free: fleet threshold $\\times${ratio:.2f} of early life",
                    fontsize=8.5)
    for a in ax:
        a.set_xlabel(r"$\tau$")
        a.axhline(0, color=GREY, lw=0.7, ls=":")
    ax[0].set_ylabel("health indicator")
    ax[0].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig08_bearing_hi.pdf", bbox_inches="tight")
    print("  fig08_bearing_hi.pdf")


# ---------------------------------------------------------------- Figure 9 ---
def fig9():
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for fd, col, mk in [("FD001", BLUE, "o"), ("FD004", RED, "s")]:
        p = f"{fl.RESULT_DIR}/v16_{fd}_runs.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        s = d[d.rmax < 1e5].groupby("rmax").rmse_cycles.agg(["mean", "std"])
        ax.errorbar(s.index, s["mean"], yerr=s["std"], marker=mk, color=col, lw=1.6,
                    capsize=3, ms=5, label=fd)
        opt = s["mean"].idxmin()
        ax.plot([opt], [s["mean"].min()], marker="*", ms=16, color=col, zorder=5)
        ax.annotate(f"{int(opt)}", (opt, s["mean"].min()), xytext=(4, -12),
                    textcoords="offset points", fontsize=8, color=col)
        ax.axhline(d.noskill.iloc[0], color=col, ls=":", lw=1)
    ax.axvspan(125, 130, color=GREEN, alpha=0.15)
    ax.text(127, ax.get_ylim()[1] * 0.95, "field\nconvention", fontsize=7,
            ha="center", va="top", color=GREEN)
    ax.set_xlabel(r"label horizon $R_{\max}$ (cycles)")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Error against the label horizon, everything else held fixed\n"
                 "(dotted: no-skill; star: empirical optimum)", fontsize=9)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig09_cmapss_horizon.pdf", bbox_inches="tight")
    print("  fig09_cmapss_horizon.pdf")


# --------------------------------------------------------------- Figure 10 ---
def fig10():
    T = fl.TAU_FINE
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ys = fl.y_power(T, 3.0)
    for g in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ax[0].plot(T, (1 - g) * (1 - T) + g * ys, lw=1.4,
                   color=plt.cm.viridis(g * 0.85), label=f"$\\gamma$={g}")
    ax[0].set_title(r"blend family $g_\gamma=(1-\gamma)(1-\tau)+\gamma\,y^*$", fontsize=8.5)
    ax[0].legend(fontsize=7, frameon=False)
    for c, col in [(0, GREY), (4, GREEN), (16, BLUE), (64, RED)]:
        s2 = lambda t, _c=c: fl.sigma2_growing(t, 0.03, _c, 2.0)
        ax[1].plot(T, fl.fisher_label(fl.y_power, T, sigma2=s2, beta=3.0), lw=1.4,
                   color=col, label=f"$c$={c}")
    ax[1].plot(T, 1 - T, color="k", ls="--", lw=1, label="linear")
    ax[1].set_title(r"$g^*$ under $\sigma^2=\sigma_0^2(1+c\tau^2)$: $g^*\!=\!y^*$ at $c\!=\!0$",
                    fontsize=8.5)
    ax[1].legend(fontsize=7, frameon=False)
    for a in ax:
        a.set_xlabel(r"$\tau$")
        a.set_ylabel("label value")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig10_label_families.pdf", bbox_inches="tight")
    print("  fig10_label_families.pdf")


# --------------------------------------------------------------- Figure 11 ---
def fig11():
    p = f"{fl.RESULT_DIR}/v2_runs_clean.csv"
    if not os.path.exists(p):
        print("  fig11 skipped (v2_runs_clean.csv missing)")
        return
    d = pd.read_csv(p)
    d = d[d.beta_src == "fleet"]
    rows = []
    for u in sorted(d.test_unit.unique()):
        s = d[d.test_unit == u]
        g = s.groupby("label")[["rmse_label", "rmse_tau"]].mean()
        if not {"linear", "fisher"} <= set(g.index):
            continue
        rows.append((u,
                     fl.improvement(g.loc["linear", "rmse_label"], g.loc["fisher", "rmse_label"]),
                     fl.improvement(g.loc["linear", "rmse_tau"], g.loc["fisher", "rmse_tau"])))
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for u, a, b in rows:
        ax.scatter(a, b, s=70, color=BLUE, edgecolor="k", lw=0.6, zorder=3)
        ax.annotate(u.replace("Bearing", "B"), (a, b), xytext=(5, 3),
                    textcoords="offset points", fontsize=7)
    lim = [-130, 100]
    ax.plot(lim, lim, color=GREY, ls=":", lw=1)
    ax.axhline(0, color="k", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.fill_between([0, 100], -130, 0, color=RED, alpha=0.07)
    ax.text(50, -110, "metrics disagree\nin sign", fontsize=7.5, ha="center", color=RED)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("improvement, error vs measured signal (%)")
    ax.set_ylabel("improvement, label-invariant (%)")
    ax.set_title("The two metrics order the labels oppositely", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig11_metric_disagreement.pdf", bbox_inches="tight")
    print("  fig11_metric_disagreement.pdf")


if __name__ == "__main__":
    fl.banner("V19 figures for R1.4")
    for f in (fig7, fig8, fig9, fig10, fig11):
        try:
            f()
        except Exception as e:
            print(f"  {f.__name__} FAILED: {e}")
