"""
V28 -- every data figure of Revision 2, drawn to one style (round 2, R2.2).

Reviewer 2 found the quality of the figures added in Revision 1 wanting. Looked at as a
reader sees them, they had five faults, and this script removes each:

  * Type of many sizes. The figures were drawn 5.35 to 5.65 in wide and scaled to the
    5.40 in text block, two of them to 0.72 and 0.66 of it, so their lettering printed at
    sizes from 5.7 to 11.8 pt, and in those two at 70 and 65 per cent of the size it was set
    at. Each figure is now drawn at the width it is printed at, and the type is set once:
    9 pt for axis labels and panel titles, 8 pt for tick labels, 7 to 7.5 pt for legends
    and annotations.
  * A sans-serif face beside a serif text. The figures now use Computer Modern, the face
    of the body text, through matplotlib's own copy of it, so they need no TeX to rebuild.
  * Sentences set as figure titles. What a figure shows is said in its caption; panels
    carry only their letter and subject.
  * In the battery figure, one cell's R^2 printed in the shared legend as though it held
    for all four. Each panel now carries its own two values.
  * Six overlapping step curves in the bearing figure. Each bearing now has its own panel,
    with the two constructions of its health indicator drawn together.

Figure 7 (Figure 8 before the figures moved to the sections that discuss them) also
changes in content: one panel per C-MAPSS subset, each with the LSTM of
v16 and the DCNN, DAST and Dual-Mixer sweeps of v26 (results/v26/), for Section 7.4.

A second pass made the figures consistent with one another and kept every label clear of
the data. Each figure is laid out at the exact width it prints at (the text width, or 0.62
of it for Figure 9), rather than cropped to its contents, so all of them span the same
measure; the linear target is drawn dashed in black, over the other curves, wherever it
appears; label values are marked at intervals of 0.2; no legend lies over a curve or a
reference line, Figure 7 carrying one legend above its four panels; a gap below 0.0001 is
given as such rather than as 0.0000; and Figure 9 shades both quadrants in which the two
scores disagree in sign, over axes drawn to the range of the data. No plotted value changes.

A third pass redrew Figures 8 and 9. Figure 8 sets its panels by operating condition,
one column each, and marks the value each construction of the health indicator takes
at failure: the one normalised by the unit's own failure value reaches zero there on
every bearing by construction, the one referenced to the other units does not.
Figure 9 sets the two scores side by side for each bearing, with their mean over the
six, and is drawn from the runs whose values Section 7.5 quotes (results/e2_runs.csv,
protocol ORACLE: the conventional single-unit 70/30 temporal split, the per-condition
exponent of the full record): its last row gives the +57.1 % and -51.6 % of the text,
the mean over bearings of each bearing's three-seed mean. Before, it was drawn from a
cross-unit run with fleet-prior exponents (results/v2_runs_clean.csv), whose two
scores disagree in sign on three bearings, not the five the text describes.

The palette is the eight-colour set of Okabe and Ito, which stays distinct under the common
forms of colour blindness. Numbering follows Revision 2, in which the new roadmap figure is
Figure 1, so the data figures are Figures 2-10.
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import fisher_lab as fl

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_r2")
TEXTWIDTH = 390.0 / 72.27            # \textwidth of the manuscript, in inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,   # cmr10 has no Unicode minus; draw it in math
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    # each figure is laid out at the size it prints at and saved at that size, not cropped,
    # so that every full-width figure spans exactly the text width
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
    "savefig.bbox": None,
})

# Okabe & Ito (2008)
BLACK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
YELLOW, BLUE, VERMIL, PURPLE = "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
GREY = "#7F7F7F"
SEQ = [GREEN, BLUE, ORANGE, VERMIL]          # four ordered series
TICKS01 = np.linspace(0, 1, 6)              # label values, marked every 0.2

TAU = np.linspace(0, 1, 4001)
FD001_BETA = 2.72


def name(u, short=False):
    """A PRONOSTIA name with its underscore: cmr10 draws '_' as a dot accent."""
    head, tail = u.replace("Bearing", "").split("_")
    return ("B" if short else "Bearing") + head + r"$\_$" + tail


def linear(a, label=r"linear $\tilde y$"):
    """The linear target, dashed and drawn over the other curves, so that it stays visible
    where one of them coincides with it."""
    a.plot(TAU, 1 - TAU, color=BLACK, ls="--", lw=1.0, label=label, zorder=4)


def gap_label(v):
    """The gap to four decimals, or as an upper bound where it would round to zero."""
    return r"$\Delta<0.0001$" if v < 5e-5 else r"$\Delta=%.4f$" % v


def save(fig, n):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig%d.pdf" % n))
    plt.close(fig)
    print("  fig%d.pdf" % n)


def _calibrated():
    import csv
    path = os.path.join(fl.RESULT_DIR, "e9_eol_anchored_fits.csv")
    out = []
    for r in csv.DictReader(io.open(path, encoding="utf-8")):
        ab = 0.0 if r["at_bound_eol"].strip().lower() == "true" else float(r["ab_eol"])
        out.append((r["cell"], ab, float(r["b_eol"])))
    return sorted(out)


CAL = _calibrated()


def y_exp(t, a):
    return (np.exp(-a * t) - np.exp(-a)) / (1 - np.exp(-a))


def y_pow(t, b):
    return 1 - t ** b


def y_batt(t, ab, b):
    if ab <= 1e-6:
        return 1.0 - t ** b
    return (np.exp(-ab * t ** b) - np.exp(-ab)) / (1 - np.exp(-ab))


def dy_batt(t, ab, b):
    if ab <= 1e-6:
        return b * t ** (b - 1)
    return ab * b * t ** (b - 1) * np.exp(-ab * t ** b) / (1 - np.exp(-ab))


def gap(y, t=TAU):
    return float(np.trapezoid((y - (1 - t)) ** 2, t))


# --------------------------------------------------------------- Figure 2 ---
def fig2():
    """Degradation trajectories of the three families against the linear label."""
    fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.70), sharey=True)
    for a in ax:
        linear(a)
        a.set_xlabel(r"$\tau$")
        a.set_yticks(TICKS01)
    for al, c in zip((1.0, 2.5, 4.0), (GREEN, BLUE, VERMIL)):
        ax[0].plot(TAU, y_exp(TAU, al), color=c,
                   label=r"$\alpha=%.1f$, %s" % (al, gap_label(gap(y_exp(TAU, al)))))
    ax[0].set_title("(a) exponential")
    ax[0].set_ylabel("normalised RUL")
    for be, c in zip((1.5, 2.0, FD001_BETA, 5.0), SEQ):
        lab = r"$\beta=%.2f$, %s" % (be, gap_label(gap(y_pow(TAU, be))))
        if abs(be - FD001_BETA) < 1e-6:
            lab += " (FD001)"
        ax[1].plot(TAU, y_pow(TAU, be), color=c, label=lab)
    ax[1].set_title("(b) power law")
    for (cell, ab, b), c in zip(CAL, SEQ):
        ax[2].plot(TAU, y_batt(TAU, ab, b), color=c,
                   label=r"%s, $b=%.2f$, %s" % (cell, b, gap_label(gap(y_batt(TAU, ab, b)))))
    ax[2].set_title("(c) calibrated cells")
    for a in ax:
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), handlelength=1.4,
                 labelspacing=0.25, fontsize=7)
    save(fig, 2)


# --------------------------------------------------------------- Figure 3 ---
def fig3():
    """The misspecification gap as a function of the degradation parameter."""
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.85))
    al = np.linspace(0.05, 5, 600)
    ax[0].plot(al, [gap(y_exp(TAU, a)) for a in al], color=BLUE)
    ax[0].axvspan(4.0 / 2, 5.5 / 2, color=VERMIL, alpha=0.13, lw=0)
    ax[0].text(2.37, 0.075, "IGBT\n" + r"$n\in[4,5.5]$", color=VERMIL, ha="center",
               va="bottom", fontsize=7.5)
    ax[0].set_xlabel(r"exponential decay rate $\alpha$")
    ax[0].set_title("(a) exponential")
    be = np.linspace(1.0, 6, 600)
    ax[1].plot(be, [gap(y_pow(TAU, b)) for b in be], color=BLUE)
    ax[1].axvspan(2.0, 5.0, color=GREEN, alpha=0.13, lw=0)
    # top left of the band, where the curve has not yet risen; the FD001 label sits below
    ax[1].text(2.12, 0.152, "bearings, " + r"$m\in[2.5,4]$", color=GREEN, ha="left",
               va="center", fontsize=7.5)
    g = gap(y_pow(TAU, FD001_BETA))
    ax[1].plot([FD001_BETA], [g], marker="*", color=ORANGE, ms=10, zorder=5, ls="none")
    ax[1].annotate(r"FD001, $\beta=%.2f$" % FD001_BETA, (FD001_BETA, g),
                   textcoords="offset points", xytext=(9, -13), color=ORANGE, fontsize=7.5)
    ax[1].set_xlabel(r"power-law exponent $\beta$")
    ax[1].set_title("(b) power law")
    # gaps marked every 0.05, at two decimals, at the width the figure prints at
    ax[0].set_yticks([0, 0.05, 0.10])
    ax[1].set_yticks([0, 0.05, 0.10, 0.15])
    for a in ax:
        a.set_ylabel(r"gap $\Delta$")
        a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(r"$%.2f$"))
    save(fig, 3)


# --------------------------------------------------------------- Figure 4 ---
def _prof(dy, t):
    i = dy ** 2
    return i / np.trapezoid(i, t)


def fig4():
    """Fisher information profiles, normalised to unit mean."""
    t = np.linspace(1e-4, 1, 3000)
    fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.78), sharey=True)
    for a in ax:
        a.axhline(1.0, color=GREY, ls=":", lw=0.9)
        a.set_xlabel(r"$\tau$")
        a.set_ylim(0, 5)
    for al, c in ((1.0, GREEN), (2.5, VERMIL)):
        ax[0].plot(t, _prof(al * np.exp(-al * t) / (1 - np.exp(-al)), t), color=c,
                   label=r"$\alpha=%.1f$" % al + (" (IGBT)" if al == 2.5 else ""))
    ax[0].set_title("(a) exponential")
    ax[0].set_ylabel(r"$\mathcal{I}_{\mathrm{RUL}}(\tau)$ / mean")
    for be, c, lab in ((1.5, GREEN, ""), (FD001_BETA, ORANGE, " (FD001)"), (5.0, VERMIL, "")):
        ax[1].plot(t, _prof(be * t ** (be - 1), t), color=c, label=r"$\beta=%.2f$" % be + lab)
    ax[1].set_title("(b) power law")
    for (cell, ab, b), c in zip(CAL, SEQ):
        ax[2].plot(t, _prof(dy_batt(t, ab, b), t), color=c, label=r"%s ($b=%.2f$)" % (cell, b))
    ax[2].set_title("(c) calibrated cells")
    # in (a) the information is concentrated early, so the legend goes where the curves are low
    for a, where in zip(ax, ("upper right", "upper left", "upper left")):
        a.legend(loc=where, handlelength=1.3, labelspacing=0.2, fontsize=7)
    save(fig, 4)


# --------------------------------------------------------------- Figure 5 ---
def fig5():
    """The optimal target under constant and under growing observation noise."""
    a_ = 2.5
    ys = y_exp(TAU, a_)
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.76), sharey=True)
    linear(ax[0], "linear")
    ax[0].fill_between(TAU, 1 - TAU, ys, color=BLUE, alpha=0.12, lw=0)
    ax[0].text(0.30, 0.56, r"$\Delta$", color=BLUE, ha="center", va="center", fontsize=9)
    ax[0].plot(TAU, ys, color=BLUE, label=r"degradation curve $y^*$")
    ax[0].plot(TAU, ys, color=VERMIL, ls=":", lw=2.0, label=r"optimal $g^*=y^*$")
    ax[0].set_title("(a) constant noise")
    ax[0].set_ylabel("label value")
    for c, col in ((0, GREY), (4, GREEN), (16, BLUE), (64, VERMIL)):
        g = fl.fisher_label(fl.y_exp, TAU, sigma2=lambda t, cc=c: 1 + cc * t ** 2, alpha=a_)
        ax[1].plot(TAU, g, color=col, label=r"$c=%d$" % c)
    linear(ax[1], "linear")
    ax[1].set_title("(b) noise growing over life")
    for a in ax:
        a.set_xlabel(r"$\tau$")
        a.set_yticks(TICKS01)
        a.legend(loc="upper right", handlelength=1.6, labelspacing=0.2, fontsize=7)
    save(fig, 5)


# --------------------------------------------------------------- Figure 6 ---
def fig6():
    """The blend family, and the optimal target under growing noise."""
    T = fl.TAU_FINE
    fig, ax = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.80), sharey=True)
    ys = fl.y_power(T, 3.0)
    # gamma = 0 is the linear target, drawn as it is in every other figure
    ax[0].plot(T, 1 - T, color=BLACK, ls="--", lw=1.0, zorder=4, label=r"$\gamma=0.00$ (linear)")
    for g, col in zip([0.25, 0.5, 0.75, 1.0], [GREEN, BLUE, ORANGE, VERMIL]):
        ax[0].plot(T, (1 - g) * (1 - T) + g * ys, color=col, label=r"$\gamma=%.2f$" % g)
    ax[0].set_title(r"(a) blend family $g_\gamma$")
    for c, col in [(0, GREY), (4, GREEN), (16, BLUE), (64, VERMIL)]:
        s2 = lambda t, _c=c: fl.sigma2_growing(t, 0.03, _c, 2.0)
        ax[1].plot(T, fl.fisher_label(fl.y_power, T, sigma2=s2, beta=3.0), color=col,
                   label=r"$c=%d$" % c)
    ax[1].plot(T, 1 - T, color=BLACK, ls="--", lw=1.0, zorder=4, label="linear")
    ax[1].set_title(r"(b) $g^*$ under noise growing over life")
    ax[0].set_ylabel("label value")
    for a in ax:
        a.set_xlabel(r"$\tau$")
        a.set_yticks(TICKS01)
        a.legend(loc="lower left", handlelength=1.6, labelspacing=0.2, fontsize=7)
    save(fig, 6)


# --------------------------------------------------------------- Figure 7 ---
def _sota_runs():
    """DCNN, DAST and Dual-Mixer sweeps of v26 (Kaggle kernels, results/v26/<kernel>/v26_runs.csv): the
    sweep kernels only, not the pilot and not the runs at the horizon of (20), which Table 8
    reports and which are not points of the swept grid."""
    import glob
    parts = []
    for p in sorted(glob.glob(os.path.join(fl.RESULT_DIR, "v26", "*", "v26_runs.csv"))):
        kernel = os.path.basename(os.path.dirname(p))
        if kernel != "pilot" and "plan" not in kernel:
            parts.append(pd.read_csv(p))
    return pd.concat(parts, ignore_index=True) if parts else None


def fig7():
    """Error against the label horizon on the four subsets, for four architectures."""
    sota = _sota_runs()
    fig, ax = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.90))
    panels = (("FD001", "(a) FD001, one operating condition"),
              ("FD003", "(b) FD003, one operating condition"),
              ("FD002", "(c) FD002, six operating conditions"),
              ("FD004", "(d) FD004, six operating conditions"))
    archs = (("lstm", "LSTM", BLUE, "o"), ("dcnn", "DCNN", VERMIL, "s"),
             ("dastc", "DAST", GREEN, "^"), ("dmix", "Dual-Mixer", PURPLE, "D"))
    for a, (fd, title) in zip(ax.flat, panels):
        lstm = pd.read_csv(os.path.join(fl.RESULT_DIR, "v16_%s_runs.csv" % fd))
        a.axhline(lstm.noskill.iloc[0], color=GREY, ls=":", lw=0.9)
        a.axvspan(125, 130, color=GREY, alpha=0.18, lw=0)
        for key, lab, col, mk in archs:
            if key == "lstm":
                d = lstm[lstm.rmax < 1e5].rename(columns={"rmse_cycles": "rmse_true"})
            elif sota is not None:
                d = sota[(sota.fd == fd) & (sota.model == key)]
            else:
                continue
            if d.empty:
                continue
            s = d.groupby("rmax").rmse_true.agg(["mean", "std"])
            a.errorbar(s.index, s["mean"], yerr=s["std"], marker=mk, color=col, ms=3.2,
                       capsize=1.8, lw=1.0, elinewidth=0.7, label=lab)
            a.plot([s["mean"].idxmin()], [s["mean"].min()], marker="*", ms=8, color=col,
                   mec=BLACK, mew=0.4, ls="none", zorder=5)
        a.set_title(title)
        a.set_xlim(40, 260)
    for a in ax[1]:
        a.set_xlabel(r"label horizon $R_{\max}$ (cycles)")
    for a in ax[:, 0]:
        a.set_ylabel("RMSE (cycles)")
    # one legend for the figure, above the panels, where it covers no data
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=col, marker=mk, ms=3.2, lw=1.0, label=lab)
               for _, lab, col, mk in archs]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, handlelength=1.8,
               columnspacing=1.6)
    save(fig, 7)


# --------------------------------------------------------------- Figure 8 ---
def fig8():
    """The two constructions of the PRONOSTIA health indicator, bearing by bearing, one
    column per operating condition, with the value each takes at failure marked."""
    import protocol_v2 as pv
    from matplotlib.lines import Line2D
    b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    names = sorted(b)
    ratio = pv.calibrate_failure_ratio([b[u]["rms"] for u in names])
    dash = (0, (3.2, 1.6))
    fig, axg = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.2), sharex=True, sharey=True)
    for u in names:
        cond, k = (int(x) for x in u.replace("Bearing", "").split("_"))
        a = axg[k - 1, cond - 1]
        t = np.linspace(0, 1, len(b[u]["rms"]))
        own = fl.monotone_hi(b[u]["rms"])
        flt = pv.deployable_hi(b[u]["rms"], ratio)
        a.axhline(0, color=GREY, lw=0.6, ls=":", zorder=1)
        a.plot(t, flt, color=BLUE, lw=1.3, ls=dash, zorder=3)
        a.plot(t, own, color=BLACK, lw=1.0, zorder=4)
        # the value at failure: zero for the first construction on every bearing
        a.plot(1, flt[-1], "o", ms=4.2, mfc="white", mec=BLUE, mew=1.0, zorder=6,
               clip_on=False)
        a.plot(1, own[-1], "o", ms=3.0, color=BLACK, zorder=7, clip_on=False)
        a.set_title(name(u), pad=3)
    for c in range(3):
        axg[0, c].annotate("operating condition %d" % (c + 1), xy=(0.5, 1.30),
                           xycoords="axes fraction", ha="center", va="bottom", fontsize=8,
                           color=GREY)
    for a in axg[1]:
        a.set_xlabel(r"$\tau$")
        a.set_xticks([0, 0.5, 1])
    for a in axg[:, 0]:
        a.set_ylabel("health indicator")
        a.set_yticks([0, 0.5, 1])
    for a in axg.ravel():
        a.set_xlim(0, 1)
        a.set_ylim(-0.05, 1.08)
    h = [Line2D([], [], color=BLACK, lw=1.0, marker="o", ms=3.0,
                label="normalised by the unit's own failure value"),
         Line2D([], [], color=BLUE, lw=1.3, ls=dash, marker="o", ms=4.2, mfc="white",
                mec=BLUE, label="referenced to a failure level calibrated on the other units")]
    fig.legend(handles=h, loc="outside lower center", ncol=2, handlelength=2.4,
               columnspacing=1.6)
    save(fig, 8)


# --------------------------------------------------------------- Figure 9 ---
def fig9():
    """The two scores bearing by bearing, from the runs Section 7.5 quotes: improvement of
    the Fisher-optimal over the linear target under the conventional protocol, each bearing
    the mean of three seeds, and their mean over the six."""
    from matplotlib.lines import Line2D
    d = pd.read_csv(os.path.join(fl.RESULT_DIR, "e2_runs.csv"))
    d = d[d.protocol == "ORACLE"]
    m = d.groupby(["bearing", "label"])[["rmse_label", "rmse_tau"]].mean()
    rows = []
    for u in sorted(d.bearing.unique()):
        lin, fis = m.loc[(u, "linear")], m.loc[(u, "fisher")]
        rows.append((u, fl.improvement(lin.rmse_label, fis.rmse_label),
                     fl.improvement(lin.rmse_tau, fis.rmse_tau)))
    xs = np.array([r[1] for r in rows])
    ys = np.array([r[2] for r in rows])
    n = len(rows)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.55))
    ypos = list(range(n, 0, -1))          # the first bearing at the top
    ymean = -0.55
    lo, hi = -130, 100
    ax.axvspan(lo, 0, color=GREY, alpha=0.08, lw=0, zorder=0)
    ax.axvline(0, color=BLACK, lw=0.6, zorder=1)

    def pair(x, y, yp):
        ax.plot([x, y], [yp, yp], color=GREY, lw=1.0, zorder=2)
        ax.plot(x, yp, "o", ms=5.2, color=BLUE, mec=BLACK, mew=0.4, zorder=4)
        ax.plot(y, yp, "D", ms=4.6, color=VERMIL, mec=BLACK, mew=0.4, zorder=4)

    for (u, x, y), yp in zip(rows, ypos):
        pair(x, y, yp)
    ax.axhline(0.45, color=GREY, lw=0.5, ls=(0, (1, 1.5)))
    pair(xs.mean(), ys.mean(), ymean)
    for val, wins in ((xs.mean(), (xs > 0).sum()), (ys.mean(), (ys > 0).sum())):
        ax.annotate(r"$%+.1f\%%$, better on %d of %d" % (val, wins, n), (val, ymean),
                    xytext=(0, -8), textcoords="offset points", ha="center", va="top",
                    fontsize=7.5)
    ax.set_yticks(ypos + [ymean])
    ax.set_yticklabels([name(u) for u, _, _ in rows] + ["mean of the six"])
    ax.set_ylim(ymean - 1.25, n + 1.0)
    ax.set_xlim(lo, hi)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xlabel("improvement of the Fisher-optimal over the linear target (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(-4, n + 0.85, "linear target better", ha="right", va="top", fontsize=7.5,
            color=GREY)
    ax.text(4, n + 0.85, "Fisher-optimal target better", ha="left", va="top", fontsize=7.5,
            color=GREY)
    h = [Line2D([], [], ls="", marker="o", ms=5.2, color=BLUE, mec=BLACK, mew=0.4,
                label="label-referenced score (error against the observed signal)"),
         Line2D([], [], ls="", marker="D", ms=4.6, color=VERMIL, mec=BLACK, mew=0.4,
                label="label-invariant score")]
    fig.legend(handles=h, loc="outside upper center", ncol=2, handletextpad=0.4,
               columnspacing=2.0)
    save(fig, 9)


# -------------------------------------------------------------- Figure 10 ---
def _y_batt_fit(tau, ab, b):
    if ab <= 1e-3 + 1e-9:
        return 1.0 - tau ** b
    return fl.y_battery(tau, ab=ab, b=b)


def fig10():
    """Measured state of health of the four cells, with both parameter sets."""
    import protocol_v2 as pv
    e9 = pd.read_csv(os.path.join(fl.RESULT_DIR, "e9_eol_anchored_fits.csv")).set_index("cell")
    fig, axg = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.35), sharex=True, sharey=True)
    for a, cell in zip(axg.ravel(), fl.BATTERY_CELLS):
        soh = np.asarray(pv.eol_anchored_soh(cell), float)
        tau = np.linspace(0, 1, len(soh))
        sub = fl.CELL_KW_SUBMITTED[cell]
        row = e9.loc[cell]
        tss = np.sum((soh - soh.mean()) ** 2)
        common = fl.y_battery(tau, **sub)
        r2c = 1 - np.sum((soh - common) ** 2) / tss
        a.plot(tau, soh, color=BLACK, lw=1.1, label="measured state of health")
        a.plot(tau, common, color=VERMIL, ls="--", label="parameters in common use")
        a.plot(tau, _y_batt_fit(tau, row["ab_eol"], row["b_eol"]), color=BLUE,
               label="least-squares calibration")
        a.set_title(r"%s:  $b=%.2f \rightarrow %.2f$" % (cell, sub["b"], row["b_eol"]))
        # each cell's own goodness of fit, under its own curves
        a.text(0.98, 0.95, r"$R^2=%.2f$ in common use" "\n" r"$R^2=%.2f$ calibrated"
               % (r2c, row["r2_eol"]), transform=a.transAxes, ha="right", va="top",
               fontsize=7.5, linespacing=1.3)
        a.set_yticks([0, 0.5, 1])
    for a in axg[1]:
        a.set_xlabel(r"$\tau$")
    for a in axg[:, 0]:
        a.set_ylabel("state of health")
    h, l = axg[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, handlelength=1.8, columnspacing=1.5)
    save(fig, 10)


if __name__ == "__main__":
    fl.banner("V28 figures of Revision 2")
    for f in (fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10):
        f()
