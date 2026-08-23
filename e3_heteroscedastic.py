"""
E3 — heteroscedastic synthetic run-to-failure experiment.  Reviewer comment R1-5.

QUESTION
--------
Under constant observation noise Corollary 1 gives g* = y*, so the Fisher
framework reduces to "use the true physics curve".  R1-5 asks for a synthetic
case in which the observation noise GROWS over the lifetime, where Corollary 3
says g* must diverge from y*, and for a three-way comparison of
    (a) linear label        1 - tau
    (b) true physics label  y*(tau)
    (c) Fisher label        g*(tau)  built with the CORRECT sigma^2(tau)
plus (d) 'fisher_wrongnoise' = g* built assuming CONSTANT noise, which isolates
how much of any benefit comes from modelling the noise at all, and
    (e) 'fisher_assume_c64' = g* built assuming the STRONGEST growing noise,
evaluated on the c = 0 (constant-noise) data.  (e) is the decisive control: if
a mis-specified growing-noise label also beats y* on constant-noise data, then
any apparent Fisher gain is a label-conditioning artefact and has nothing to do
with modelling the noise.

DATA
----
y*(tau) from fl.PHYS, observed as  y_obs = y*(tau) + z * sqrt(sigma2_growing(tau,s0,c,p))
with z ~ N(0,1) drawn ONCE per (replicate, unit) and re-used for every c, so the
c-sweep is a common-random-numbers sweep and the c-trend is not noise.
Several units per configuration; units are split into disjoint train / test sets.

TWO EVALUATION PROTOCOLS (both reported — they answer different questions)
-------------------------------------------------------------------------
Protocol A  "paper-faithful": each unit is split 70/30 in time, models train on
    tau in [0.10, 0.70] and are tested on tau in [0.72, 1.00] of HELD-OUT units.
    This is the protocol of the submitted manuscript.  Because tau is one of the
    input features (fl.build_dataset, extra='bearing'), the test window is a
    pure tau-EXTRAPOLATION regime.
Protocol B  "multi-unit hold-out": models train on the COMPLETE lives of the
    training units and are tested on the complete lives of held-out units, i.e.
    tau-INTERPOLATION.  This is the regime in which Theorem 1 / Corollary 3 are
    stated (the label must resolve the whole lifetime), so it is the primary
    test of contribution C1.

PRIMARY METRIC is rmse_tau (label-invariant, prediction inverted through its own
label back to normalised time).  rmse_label is reported too but it is RIGGED in
this experiment: the observations are y* + noise, so the physics label is being
scored against (a noisy copy of) its own target while the linear and Fisher
labels are scored against a curve they were never asked to predict.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

import fisher_lab as fl

T_START = time.time()
PREFIX = "e3_"

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
WIN = fl.BEARING_WIN            # 20
N_PTS = 200                     # samples per synthetic unit  -> 180 windows
N_TRAIN_UNITS = 4
N_TEST_UNITS = 4
S0 = 0.02                       # sigma(0); at c=64 sigma(1) = 0.02*sqrt(65) = 0.161
P_NOISE = 2.0
C_GRID = [0.0, 1.0, 4.0, 16.0, 64.0]
C_ASSUMED = 64.0                # for the mis-specified control label
PHYS_SETTINGS = [("power", dict(beta=3.0)), ("exp", dict(alpha=3.0))]
SEEDS = fl.SEEDS[:3]            # 3 replicates  (budget: CPU-only, shared box)
EPOCHS = 60
ARCH = "lstm"
THREADS = 2
TG = fl.TAU_FINE
BINS = [(0.10, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 0.85), (0.85, 1.001)]
BUDGET_S = 46 * 60              # soft deadline

ALL_LABELS = ["linear", "physics", "fisher", "fisher_wrongnoise",
              "fisher_assume_c64"]

if os.environ.get("E3_SMOKE"):          # plumbing check only — NOT a result
    PREFIX = "e3_SMOKE_"
    N_PTS, N_TRAIN_UNITS, N_TEST_UNITS = 80, 2, 2
    C_GRID = [0.0, 64.0]
    SEEDS = fl.SEEDS[:2]
    EPOCHS = 2
    print("*** SMOKE MODE — numbers are meaningless ***")


def sigma2_of(c, s0=S0, p=P_NOISE):
    return lambda t: fl.sigma2_growing(t, s0, c, p)


def make_labels(kind, c, phys_kw):
    """The five label families, all as callables of tau, plus their grids."""
    f_ok, g_ok = fl.standard_label_fns(kind, sigma2=sigma2_of(c), **phys_kw)
    f_wr, g_wr = fl.standard_label_fns(kind, sigma2=None, **phys_kw)
    f_64, g_64 = fl.standard_label_fns(kind, sigma2=sigma2_of(C_ASSUMED), **phys_kw)
    fns = {"linear": f_ok["linear"], "physics": f_ok["physics"],
           "fisher": f_ok["fisher"], "fisher_wrongnoise": f_wr["fisher"],
           "fisher_assume_c64": f_64["fisher"]}
    grids = {"linear": g_ok["linear"], "physics": g_ok["physics"],
             "fisher": g_ok["fisher"], "fisher_wrongnoise": g_wr["fisher"],
             "fisher_assume_c64": g_64["fisher"]}
    return fns, grids


def labels_to_train(c):
    base = ["linear", "physics", "fisher"]
    # at c = 0 the correct-noise g* IS the constant-noise g*, so
    # 'fisher_wrongnoise' is a bit-for-bit duplicate -> copy instead of retrain,
    # and spend the run on the mis-specification control instead.
    base.append("fisher_assume_c64" if c == 0.0 else "fisher_wrongnoise")
    return base


# ---------------------------------------------------------------------------
# synthetic generator  (common random numbers across c)
# ---------------------------------------------------------------------------
def z_draw(rep, unit, role, n=N_PTS):
    seed = 700000 + 1000 * rep + 10 * unit + (0 if role == "tr" else 5)
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


def gen_signal(kind, phys_kw, c, z):
    tau = np.linspace(0.0, 1.0, len(z))
    sd = np.sqrt(fl.sigma2_growing(tau, S0, c, P_NOISE))
    return fl.PHYS[kind](tau, **phys_kw) + z * sd


def merge_test(dss, labels):
    keys = ["Xte", "y_obs_te", "tau_te"] + [f"{l}_te" for l in labels]
    return {k: np.concatenate([d[k] for d in dss]) for k in keys}


def build_cell(kind, phys_kw, c, rep, fns, protocol):
    if protocol == "B":
        sp_tr, sp_te = 1.0, 0.0
    else:
        sp_tr, sp_te = 0.7, 0.7
    tr = [fl.build_dataset(gen_signal(kind, phys_kw, c, z_draw(rep, u, "tr")),
                           fns, WIN, split=sp_tr, extra="bearing")
          for u in range(N_TRAIN_UNITS)]
    te = [fl.build_dataset(gen_signal(kind, phys_kw, c, z_draw(rep, u, "te")),
                           fns, WIN, split=sp_te, extra="bearing")
          for u in range(N_TEST_UNITS)]
    Xtr = np.concatenate([d["Xtr"] for d in tr])
    return tr, merge_test(te, list(fns)), Xtr


def bin_rmse(tau_hat, tau_true):
    out = {}
    for lo, hi in BINS:
        m = (tau_true >= lo) & (tau_true < hi)
        out[f"rmse_tau_{lo:.2f}_{hi:.2f}"] = (
            fl.rmse(tau_hat[m], tau_true[m]) if m.sum() else np.nan)
    return out


# ===========================================================================
# E3.1  mechanism:  g* vs y* as the noise growth c increases
# ===========================================================================
fl.banner("E3.1  label geometry — does g* diverge from y* as c grows?")
mech_rows = []
for kind, kw in PHYS_SETTINGS:
    y = fl.PHYS[kind](TG, **kw)
    lin = fl.y_linear(TG)
    tag = f"{kind}({','.join(f'{k}={v}' for k, v in kw.items())})"
    print(f"\n  {tag}   sigma^2 = {S0}^2 (1 + c tau^{P_NOISE:.0f})")
    print("    c      ||g*-y*||_2  sup|g*-y*|   ||g*-lin||_2   CVI      "
          "J[lin]    J[y*]     J[g*]     J_min")
    for c in C_GRID:
        s2 = sigma2_of(c)
        g = fl.fisher_label(fl.PHYS[kind], TG, sigma2=s2, **kw)
        I = fl.fisher_info(fl.PHYS[kind], TG, sigma2=s2, **kw)
        l2 = float(np.sqrt(np.trapezoid((g - y) ** 2, TG)))
        sup = float(np.max(np.abs(g - y)))
        l2lin = float(np.sqrt(np.trapezoid((g - lin) ** 2, TG)))
        cvi = fl.compute_CVI(fl.PHYS[kind], TG, sigma2=s2, **kw)
        J_lin, J_y, J_g = (fl.J_functional(lin, I, TG), fl.J_functional(y, I, TG),
                           fl.J_functional(g, I, TG))
        J_min = float(np.trapezoid(np.sqrt(np.maximum(I, 0)), TG)) ** 2
        mech_rows.append(dict(physics=tag, kind=kind, c=c, s0=S0, p=P_NOISE,
                              l2_g_minus_ystar=l2, sup_g_minus_ystar=sup,
                              l2_g_minus_linear=l2lin, CVI=cvi,
                              J_linear=J_lin, J_physics=J_y, J_fisher=J_g,
                              J_theoretical_min=J_min,
                              sigma_at_1_over_sigma_at_0=float(np.sqrt(1 + c))))
        print(f"    {c:>5.0f}  {l2:>10.5f}  {sup:>10.5f}  {l2lin:>12.5f}  "
              f"{cvi:>6.3f}  {J_lin:>8.1f}  {J_y:>8.1f}  {J_g:>8.1f}  {J_min:>8.1f}")

    g0 = fl.fisher_label(fl.PHYS[kind], TG, sigma2=sigma2_of(0.0), **kw)
    print(f"    CHECK c=0:  max|g* - y*| = {np.abs(g0 - y).max():.3e}   "
          f"(Corollary 1: should be 0 up to quadrature error)")
    gw = fl.fisher_label(fl.PHYS[kind], TG, sigma2=None, **kw)
    print(f"    CHECK c=0:  max|g*(sigma2=const) - g*(sigma2=None)| = "
          f"{np.abs(g0 - gw).max():.3e}")

df_mech = pd.DataFrame(mech_rows)
fl.save_csv(df_mech, PREFIX + "mechanism.csv")


# ===========================================================================
# sweep driver
# ===========================================================================
def run_sweep(protocol, phys_settings, c_grid, tag):
    rows = []
    n_cells = len(phys_settings) * len(c_grid) * len(SEEDS)
    k = 0
    for kind, kw in phys_settings:
        ptag = f"{kind}({','.join(f'{a}={b}' for a, b in kw.items())})"
        for c in c_grid:
            fns, grids = make_labels(kind, c, kw)
            # numeric proof that the c=0 duplicate really is a duplicate
            dup_err = float(np.max(np.abs(grids["fisher"] -
                                          grids["fisher_wrongnoise"])))
            for rep, seed in enumerate(SEEDS):
                k += 1
                tr, T, Xtr = build_cell(kind, kw, c, rep, fns, protocol)
                tau_te = T["tau_te"]
                base_const = fl.rmse(np.full_like(tau_te, tau_te.mean()), tau_te)
                emp_sd = float(np.std(T["y_obs_te"] -
                                      fl.PHYS[kind](tau_te, **kw)))
                print(f"\n  [{tag} {k}/{n_cells}] {ptag} c={c:>4.0f} seed={seed} "
                      f"Ntr={len(Xtr)} Nte={len(T['Xte'])} "
                      f"tau_te=[{tau_te.min():.2f},{tau_te.max():.2f}] "
                      f"sd(resid_te)={emp_sd:.4f}  "
                      f"const-predictor rmse_tau={base_const:.4f}", flush=True)
                cache = {}
                for lab in labels_to_train(c):
                    ytr = np.concatenate([d[f"{lab}_tr"] for d in tr])
                    t0 = time.time()
                    net = fl.train_net(Xtr, ytr, arch=ARCH, seed=seed,
                                       epochs=EPOCHS, threads=THREADS)
                    ev = fl.evaluate(net, T, lab, grids)
                    dt = time.time() - t0
                    late = tau_te >= 0.70
                    row = dict(protocol=protocol, physics=ptag, kind=kind, c=c,
                               seed=seed, rep=rep, label=lab, arch=ARCH,
                               n_train=len(Xtr), n_test=len(T["Xte"]),
                               rmse_tau=ev["rmse_tau"],
                               rmse_tau_late=fl.rmse(ev["tau_hat"][late],
                                                     tau_te[late]),
                               rmse_label=ev["rmse_label"],
                               rmse_own_target=ev["rmse_own_target"],
                               rmse_rul=ev["rmse_rul"], mae_tau=ev["mae_tau"],
                               const_predictor_rmse_tau=base_const,
                               resid_sd_test=emp_sd, copied=False,
                               train_seconds=dt)
                    row.update(bin_rmse(ev["tau_hat"], tau_te))
                    rows.append(row)
                    cache[lab] = row
                    print(f"      {lab:<18} rmse_tau={ev['rmse_tau']:.4f}  "
                          f"late={row['rmse_tau_late']:.4f}  "
                          f"rmse_label={ev['rmse_label']:.4f}  "
                          f"own={ev['rmse_own_target']:.4f}  [{dt:.1f}s]",
                          flush=True)
                if c == 0.0:                       # duplicate, not retrained
                    r = dict(cache["fisher"])
                    r["label"] = "fisher_wrongnoise"
                    r["copied"] = True
                    r["train_seconds"] = 0.0
                    rows.append(r)
                    print(f"      fisher_wrongnoise  == fisher at c=0 "
                          f"(max label diff {dup_err:.2e}) -> copied, not retrained")
    return pd.DataFrame(rows)


# ===========================================================================
# E3.2  PRIMARY sweep — Protocol B (multi-unit hold-out, tau-interpolation)
# ===========================================================================
fl.banner("E3.2  PRIMARY sweep — Protocol B (multi-unit hold-out, "
          "full-life training)")
df_B = run_sweep("B", PHYS_SETTINGS, C_GRID, "B")
fl.save_csv(df_B, PREFIX + "sweep_protocolB.csv")
print(f"\n  Protocol B done, elapsed {(time.time()-T_START)/60:.1f} min")


# ===========================================================================
# E3.3  Protocol A (paper-faithful 70/30 in-time split, tau-extrapolation)
# ===========================================================================
elapsed = time.time() - T_START
df_A = pd.DataFrame()
A_SETTINGS = PHYS_SETTINGS[:1]           # power only (budget)
A_CGRID = [0.0, 64.0]                    # the two extremes (budget)
if elapsed < BUDGET_S * 0.80:
    fl.banner("E3.3  Protocol A — paper-faithful 70/30 in-time split "
              "(power-law only, c in {0, 64})")
    df_A = run_sweep("A", A_SETTINGS, A_CGRID, "A")
    fl.save_csv(df_A, PREFIX + "sweep_protocolA.csv")
else:
    print("\n  !! Protocol A SKIPPED — time budget exhausted "
          f"({elapsed/60:.1f} min).")


# ===========================================================================
# E3.4  statistics
# ===========================================================================
fl.banner("E3.4  paired comparisons  (primary metric = rmse_tau)")
df_all = pd.concat([df_B, df_A], ignore_index=True) if len(df_A) else df_B
fl.save_csv(df_all, PREFIX + "all_runs.csv")

METRICS = ["rmse_tau", "rmse_tau_late", "rmse_label"]
pair_rows = []
for (proto, ptag, c), g in df_all.groupby(["protocol", "physics", "c"]):
    piv = g.pivot_table(index="rep", columns="label", values=METRICS)
    for metric in METRICS:
        for new, base in [("fisher", "physics"), ("fisher", "linear"),
                          ("fisher", "fisher_wrongnoise"),
                          ("fisher_assume_c64", "physics"),
                          ("physics", "linear")]:
            if (metric, new) not in piv.columns or (metric, base) not in piv.columns:
                continue
            a = piv[(metric, base)].to_numpy(float)
            b = piv[(metric, new)].to_numpy(float)
            if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
                continue
            imp = (a - b) / a * 100.0                 # per-replicate % reduction
            d = a - b
            if len(d) >= 2 and np.std(d) > 0:
                t, p = stats.ttest_rel(a, b)
            else:
                t, p = np.nan, np.nan
            pair_rows.append(dict(
                protocol=proto, physics=ptag, c=c, metric=metric,
                comparison=f"{new}_vs_{base}",
                base_mean=a.mean(), base_std=a.std(ddof=1) if len(a) > 1 else 0.0,
                new_mean=b.mean(), new_std=b.std(ddof=1) if len(b) > 1 else 0.0,
                mean_improvement_pct=imp.mean(),
                std_improvement_pct=imp.std(ddof=1) if len(imp) > 1 else 0.0,
                mean_abs_diff=d.mean(), n_rep=len(d),
                n_rep_favouring_new=int((d > 0).sum()),
                t_stat=t, p_value=p,
                exceeds_seed_noise=bool(abs(d.mean()) >
                                        max(a.std(ddof=1) if len(a) > 1 else 0.0,
                                            b.std(ddof=1) if len(b) > 1 else 0.0))))
df_pair = pd.DataFrame(pair_rows)
fl.save_csv(df_pair, PREFIX + "paired.csv")

for proto in df_all["protocol"].unique():
    print(f"\n  ---- protocol {proto} : mean +- std of rmse_tau over "
          f"{len(SEEDS)} replicates ----")
    for ptag in sorted(df_all[df_all.protocol == proto]["physics"].unique()):
        print(f"    {ptag}")
        sub = df_all[(df_all.protocol == proto) & (df_all.physics == ptag)]
        labs = [l for l in ALL_LABELS if l in set(sub["label"])]
        print("      c   " + "".join(f"{l[:17]:>19}" for l in labs))
        for c in sorted(sub["c"].unique()):
            cells = []
            for l in labs:
                s = sub[(sub.c == c) & (sub.label == l)]["rmse_tau"]
                cells.append(f"{s.mean():.4f}+-{s.std(ddof=1):.4f}"
                             if len(s) else " " * 13)
            print(f"      {c:>3.0f} " + "".join(f"{x:>19}" for x in cells))

print("\n  ---- headline paired tests on rmse_tau (fisher vs physics) ----")
sel = df_pair[(df_pair.metric == "rmse_tau") &
              (df_pair.comparison == "fisher_vs_physics")]
for _, r in sel.sort_values(["protocol", "physics", "c"]).iterrows():
    print(f"    [{r.protocol}] {r.physics:<16} c={r.c:>4.0f}  "
          f"physics {r.base_mean:.4f}+-{r.base_std:.4f} -> "
          f"fisher {r.new_mean:.4f}+-{r.new_std:.4f}   "
          f"{r.mean_improvement_pct:+7.2f}% +-{r.std_improvement_pct:5.2f}  "
          f"wins {r.n_rep_favouring_new}/{r.n_rep}  p={r.p_value:.4f}  "
          f"{'EXCEEDS' if r.exceeds_seed_noise else 'within'} seed noise")

print("\n  ---- headline paired tests on rmse_tau (fisher vs linear) ----")
sel2 = df_pair[(df_pair.metric == "rmse_tau") &
               (df_pair.comparison == "fisher_vs_linear")]
for _, r in sel2.sort_values(["protocol", "physics", "c"]).iterrows():
    print(f"    [{r.protocol}] {r.physics:<16} c={r.c:>4.0f}  "
          f"linear {r.base_mean:.4f}+-{r.base_std:.4f} -> "
          f"fisher {r.new_mean:.4f}+-{r.new_std:.4f}   "
          f"{r.mean_improvement_pct:+7.2f}% +-{r.std_improvement_pct:5.2f}  "
          f"wins {r.n_rep_favouring_new}/{r.n_rep}  p={r.p_value:.4f}")

print("\n  ---- CONTROL: mis-specified g*(assume c=64) on c=0 data ----")
sel3 = df_pair[(df_pair.metric == "rmse_tau") & (df_pair.c == 0.0) &
               (df_pair.comparison == "fisher_assume_c64_vs_physics")]
if len(sel3):
    for _, r in sel3.iterrows():
        print(f"    [{r.protocol}] {r.physics:<16} c=0  physics {r.base_mean:.4f}"
              f" -> g*(assume c=64) {r.new_mean:.4f}   "
              f"{r.mean_improvement_pct:+7.2f}% +-{r.std_improvement_pct:5.2f}"
              f"  wins {r.n_rep_favouring_new}/{r.n_rep}")
    print("    If this is strongly POSITIVE the 'Fisher gain' is a label-"
          "conditioning artefact, not noise modelling.")
else:
    print("    (not available)")

# per-tau-bin decomposition, protocol B, extreme c
fl.banner("E3.5  where does the difference live?  rmse_tau by tau bin "
          "(protocol B, mean over replicates)")
bincols = [f"rmse_tau_{lo:.2f}_{hi:.2f}" for lo, hi in BINS]
for ptag in sorted(df_B["physics"].unique()):
    for c in [0.0, 64.0]:
        sub = df_B[(df_B.physics == ptag) & (df_B.c == c)]
        if not len(sub):
            continue
        print(f"\n  {ptag}  c={c:.0f}")
        print("    label              " + "".join(f"{b[9:]:>14}" for b in bincols))
        for l in ALL_LABELS:
            s = sub[sub.label == l]
            if not len(s):
                continue
            print(f"    {l:<18} " + "".join(f"{s[b].mean():>14.4f}" for b in bincols))

# ===========================================================================
# E3.6  figure
# ===========================================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(C_GRID)))
    for i, (kind, kw) in enumerate(PHYS_SETTINGS):
        ptag = f"{kind}({','.join(f'{a}={b}' for a, b in kw.items())})"
        y = fl.PHYS[kind](TG, **kw)

        ax = axes[i, 0]
        ax.plot(TG, fl.y_linear(TG), "k--", lw=1.6, label="linear $1-\\tau$")
        ax.plot(TG, y, "r-", lw=2.4, label="physics $y^*$")
        for j, c in enumerate(C_GRID):
            g = fl.fisher_label(fl.PHYS[kind], TG, sigma2=sigma2_of(c), **kw)
            ax.plot(TG, g, color=cols[j], lw=1.5, label=f"$g^*$, c={c:.0f}")
        ax.set_xlabel(r"$\tau$"); ax.set_ylabel("label")
        ax.set_title(f"(i) labels — {ptag}")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)

        ax = axes[i, 1]
        m = df_mech[df_mech.physics == ptag]
        ax.plot(m.c, m.l2_g_minus_ystar, "o-", label=r"$\|g^*-y^*\|_2$")
        ax.plot(m.c, m.sup_g_minus_ystar, "s--", label=r"$\sup|g^*-y^*|$")
        ax.set_xlabel("noise growth $c$"); ax.set_ylabel("curve distance")
        ax.set_title(f"(ii) divergence of $g^*$ from $y^*$ — {ptag}")
        ax.legend(fontsize=8); ax.grid(alpha=.3)

        ax = axes[i, 2]
        sub = df_B[df_B.physics == ptag]
        style = {"linear": ("k", "s", "--"), "physics": ("r", "o", "-"),
                 "fisher": ("tab:blue", "^", "-"),
                 "fisher_wrongnoise": ("tab:orange", "v", ":"),
                 "fisher_assume_c64": ("tab:green", "*", ":")}
        for l in ALL_LABELS:
            s = sub[sub.label == l].groupby("c")["rmse_tau"]
            if not len(s):
                continue
            mu, sd = s.mean(), s.std(ddof=1)
            cc, mk, ls = style[l]
            ax.errorbar(mu.index, mu.values, yerr=sd.values, color=cc, marker=mk,
                        ls=ls, capsize=3, lw=1.6, ms=5, label=l)
        cb = sub["const_predictor_rmse_tau"].mean()
        ax.axhline(cb, color="grey", lw=1, ls="-.",
                   label=f"const-predictor ({cb:.3f})")
        ax.set_xlabel("noise growth $c$")
        ax.set_ylabel(r"RMSE$_\tau$ (label-invariant)")
        ax.set_title(f"(iii) protocol B, {ARCH}, mean$\\pm$sd of {len(SEEDS)} seeds")
        ax.legend(fontsize=7); ax.grid(alpha=.3)

    fig.suptitle("E3 — heteroscedastic synthetic study (R1-5): Fisher label "
                 "vs true physics label under growing observation noise",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fp = os.path.join(fl.FIG_DIR, PREFIX + "heteroscedastic.pdf")
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  figure -> {fp}")
except Exception as exc:                                        # noqa: BLE001
    print(f"\n  !! figure failed: {exc!r}")

# ===========================================================================
# summary json
# ===========================================================================
def cell(proto, ptag, c, lab, metric="rmse_tau"):
    s = df_all[(df_all.protocol == proto) & (df_all.physics == ptag) &
               (df_all.c == c) & (df_all.label == lab)][metric]
    if not len(s):
        return None
    return dict(mean=float(s.mean()),
                std=float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                per_seed=[float(x) for x in s])


summary = dict(
    experiment="E3", reviewer_comment="R1-5",
    config=dict(win=WIN, n_pts=N_PTS, n_train_units=N_TRAIN_UNITS,
                n_test_units=N_TEST_UNITS, s0=S0, p_noise=P_NOISE,
                c_grid=C_GRID, c_assumed_control=C_ASSUMED,
                physics=[f"{k}{kw}" for k, kw in PHYS_SETTINGS],
                seeds=SEEDS, epochs=EPOCHS, arch=ARCH,
                protocolA_scope=dict(physics=[k for k, _ in A_SETTINGS],
                                     c=A_CGRID) if len(df_A) else None),
    mechanism=df_mech.to_dict(orient="records"),
    headline=dict(
        protocolB=[{"physics": ptag, "c": c,
                    **{l: cell("B", ptag, c, l) for l in ALL_LABELS}}
                   for ptag in sorted(df_B["physics"].unique())
                   for c in sorted(df_B["c"].unique())],
    ),
    paired=df_pair.to_dict(orient="records"),
    runtime_min=(time.time() - T_START) / 60.0,
)
fl.save_json(summary, PREFIX + "summary.json")

fl.banner(f"E3 done.  total wall clock {(time.time()-T_START)/60:.1f} min")
print("  results/:", ", ".join(sorted(
    f for f in os.listdir(fl.RESULT_DIR) if f.startswith(PREFIX))))
