"""
V25 — regenerate Figures 1-4 with the degradation-family assignments the revision
establishes.

Two things change relative to the versions carried over from the submitted manuscript:

  * C-MAPSS is drawn on the POWER-LAW panels, not the exponential ones. Section 7.9
    rejects the exponential family for FD001 (R^2 = -0.185, worse than a constant) in
    favour of a power law with beta = 2.72 (R^2 = +0.888). This matters most in Figure 3:
    the exponential profile puts Fisher information in EARLY life and the power law puts
    it at END of life, so the old assignment showed the benchmark's profile backwards.

  * The battery panels use the least-squares exponents of Table 9 (b = 0.98 to 2.25),
    fitted on the end-of-life-anchored window rather than on the clipped record, and so
    rather than the conventionally assumed b <= 1.  Two of the four cells fade almost
    linearly before end of life; only B0005 and B0007 keep a knee.

Every number printed on the figures is computed here from the definitions.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fisher_lab as fl

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
FIG = fl.FIG_DIR
BLUE, RED, GREEN, GREY, ORANGE = "#4C72B0", "#C44E52", "#55A868", "#888888", "#DD8452"

TAU = np.linspace(0, 1, 4001)
FD001_BETA = 2.72     # Section 7.9: the fit is 2.716, reported and tabulated as 2.72,
                      # so the figures show the same value the text and Table 2 use
# Table 9, fitted on the end-of-life-anchored window (e9_eol_anchored_fits.py).
# B0006 and B0018 reach the lower bound on alpha_b, where the family tends to the
# power law 1 - tau^b; y_batt takes that limit exactly rather than evaluating at 1e-3.
CAL = [("B0005", 1.353, 2.243), ("B0006", 0.0, 1.120),
       ("B0007", 2.602, 2.247), ("B0018", 0.0, 0.975)]


def y_exp(t, a):
    return (np.exp(-a * t) - np.exp(-a)) / (1 - np.exp(-a))


def y_pow(t, b):
    return 1 - t ** b


def y_batt(t, ab, b):
    if ab <= 1e-6:                       # alpha_b -> 0 limit of the stretched exponential
        return 1.0 - t ** b
    return (np.exp(-ab * t ** b) - np.exp(-ab)) / (1 - np.exp(-ab))


def dy_batt(t, ab, b):
    """|dy*/dtau| up to a constant; sqrt of the Fisher information under constant noise."""
    if ab <= 1e-6:
        return b * t ** (b - 1)
    return ab * b * t ** (b - 1) * np.exp(-ab * t ** b) / (1 - np.exp(-ab))


def gap(y, t=TAU):
    return float(np.trapezoid((y - (1 - t)) ** 2, t))


def fig1():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
    for a in ax:
        a.plot(TAU, 1 - TAU, color="k", ls="--", lw=1.2, label=r"linear $\tilde y$")
        a.set_xlabel(r"normalised time $\tau$")
    for al, c in zip((1.0, 2.5, 4.0), (GREEN, BLUE, RED)):
        ax[0].plot(TAU, y_exp(TAU, al), color=c, lw=1.5,
                   label=rf"$\alpha={al}$, $\Delta$={gap(y_exp(TAU, al)):.4f}")
    ax[0].set_title("(a) exponential", fontsize=9)
    ax[0].set_ylabel("normalised RUL")
    for be, c in zip((1.5, 2.0, FD001_BETA, 5.0), (GREEN, BLUE, ORANGE, RED)):
        lab = rf"$\beta={be:.2f}$, $\Delta$={gap(y_pow(TAU, be)):.4f}"
        if abs(be - FD001_BETA) < 1e-6:
            lab += "  (C-MAPSS FD001)"
        ax[1].plot(TAU, y_pow(TAU, be), color=c, lw=1.5, label=lab)
    ax[1].set_title("(b) power law (Paris' law, bearings; C-MAPSS)", fontsize=9)
    for (cell, ab, b), c in zip(CAL, (GREEN, BLUE, ORANGE, RED)):
        ax[2].plot(TAU, y_batt(TAU, ab, b), color=c, lw=1.5,
                   label=rf"{cell}: $b$={b:.2f}, $\Delta$={gap(y_batt(TAU, ab, b)):.4f}")
    ax[2].set_title("(c) stretched exponential, calibrated cells", fontsize=9)
    # panel (b) rises to 1 across most of the range, so the upper right is occupied;
    # the lower left is the only clear region there.
    for a, loc in zip(ax, ("upper right", "lower left", "upper right")):
        a.legend(frameon=False, fontsize=7.2, loc=loc)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1.pdf", bbox_inches="tight")
    print("  fig1.pdf")


def fig2():
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1))
    al = np.linspace(0.05, 5, 600)
    ax[0].plot(al, [gap(y_exp(TAU, a)) for a in al], color=BLUE, lw=1.6)
    ax[0].axvspan(4.0 / 2, 5.5 / 2, color=RED, alpha=0.15)
    ax[0].text(2.4, 0.012, "IGBT\n" + r"($n\in[4,5.5]$)", fontsize=7.5, color=RED, ha="center")
    for a_ in (2.0, 2.75):
        ax[0].plot([a_], [gap(y_exp(TAU, a_))], "o", color=RED, ms=4)
    ax[0].set_xlabel(r"exponential decay rate $\alpha$")
    ax[0].set_title("(a) exponential degradation", fontsize=9)

    be = np.linspace(1.0, 6, 600)
    ax[1].plot(be, [gap(y_pow(TAU, b)) for b in be], color=BLUE, lw=1.6)
    ax[1].axvspan(2.0, 5.0, color=GREEN, alpha=0.15)
    # keep the band label well clear of the FD001 annotation, which sits near beta = 2.7
    ax[1].text(4.55, 0.028, "bearing\n" + r"($m\in[2.5,4]$)", fontsize=7.5, color=GREEN,
               ha="center")
    g = gap(y_pow(TAU, FD001_BETA))
    ax[1].plot([FD001_BETA], [g], "*", color=ORANGE, ms=13, zorder=5)
    ax[1].annotate(rf"C-MAPSS FD001, $\beta$={FD001_BETA:.2f}" "\n" rf"$\Delta$={g:.4f}",
                   (FD001_BETA, g), textcoords="offset points", xytext=(10, -26),
                   fontsize=7.5, color=ORANGE)
    ax[1].set_xlabel(r"power-law exponent $\beta$")
    ax[1].set_title("(b) power-law degradation", fontsize=9)
    for a in ax:
        a.set_ylabel(r"misspecification gap $\Delta$")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2.pdf", bbox_inches="tight")
    print("  fig2.pdf")


def _prof(dy, t):
    I = dy ** 2
    return I / np.trapezoid(I, t)


def fig3():
    t = np.linspace(1e-4, 1, 3000)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
    for a in ax:
        a.axhline(1.0, color=GREY, ls=":", lw=1.2)
        a.set_xlabel(r"normalised time $\tau$")
        a.set_ylim(0, 5)
    for al, c in ((1.0, GREEN), (2.5, RED)):
        ax[0].plot(t, _prof(al * np.exp(-al * t) / (1 - np.exp(-al)), t), color=c, lw=1.6,
                   label=rf"$\alpha={al}$" + ("  (IGBT)" if al == 2.5 else ""))
    ax[0].set_title("(a) exponential: information early", fontsize=9)
    ax[0].set_ylabel(r"$\mathcal{I}_{\mathrm{RUL}}(\tau)\,/\,\mathrm{mean}$")
    for be, c, lab in ((1.5, GREEN, ""), (FD001_BETA, ORANGE, "  (C-MAPSS FD001)"),
                       (5.0, RED, "")):
        ax[1].plot(t, _prof(be * t ** (be - 1), t), color=c, lw=1.6,
                   label=rf"$\beta={be:.2f}$" + lab)
    ax[1].set_title("(b) power law: information at end of life", fontsize=9)
    for (cell, ab, b), c in zip(CAL, (GREEN, BLUE, ORANGE, RED)):
        ax[2].plot(t, _prof(dy_batt(t, ab, b), t), color=c, lw=1.6,
                   label=rf"{cell} ($b$={b:.2f})")
    ax[2].set_title("(c) calibrated cells: a knee on two of the four", fontsize=9)
    for a in ax:
        a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3.pdf", bbox_inches="tight")
    print("  fig3.pdf")


def fig4():
    a_ = 2.5
    ys = y_exp(TAU, a_)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True)
    ax[0].plot(TAU, 1 - TAU, color="k", ls="--", lw=1.2, label="linear")
    ax[0].plot(TAU, ys, color=BLUE, lw=1.7, label=r"true trajectory $y^*$")
    ax[0].fill_between(TAU, 1 - TAU, ys, color=BLUE, alpha=0.15)
    ax[0].plot(TAU, ys, color=RED, ls=":", lw=2.4, label=r"optimal $g^*=y^*$ (Corollary 1)")
    ax[0].set_title(rf"(a) constant noise: $\Delta$={gap(ys):.4f}", fontsize=9)
    ax[0].set_ylabel("label value")
    for c, col in ((0, GREY), (4, GREEN), (16, BLUE), (64, RED)):
        g = fl.fisher_label(fl.y_exp, TAU, sigma2=lambda t, cc=c: 1 + cc * t ** 2, alpha=a_)
        ax[1].plot(TAU, g, color=col, lw=1.6, label=rf"$c={c}$")
    ax[1].plot(TAU, 1 - TAU, color="k", ls="--", lw=1.0, label="linear")
    ax[1].set_title(r"(b) $\sigma^2=\sigma_0^2(1+c\tau^2)$: resolution moves early", fontsize=9)
    for a in ax:
        a.set_xlabel(r"normalised time $\tau$")
        a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4.pdf", bbox_inches="tight")
    print("  fig4.pdf")


if __name__ == "__main__":
    fl.banner("V25 regenerate Figures 1-4 with corrected family assignments")
    os.makedirs(FIG, exist_ok=True)
    fig1(); fig2(); fig3(); fig4()
