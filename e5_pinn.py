"""
E5 — physics-informed neural network (PINN) baseline.   Reviewer comment R1-6.

R1-6 asks for a PINN baseline. A PINN puts physics in the LOSS while keeping the
conventional linear label; this paper puts physics in the LABEL and leaves the
loss alone. E5 runs the three-way comparison plus the combination.

    Arm A   linear label            + plain MSE                (paper baseline)
    Arm B   linear label            + physics residual (PINN)   <- R1-6
    Arm C   Fisher-optimal label    + plain MSE                (paper method)
    Arm D   Fisher-optimal label    + physics residual         (combination)

--------------------------------------------------------------------------------
EXACT PHYSICS RESIDUALS USED
--------------------------------------------------------------------------------
Let p_i = network output for window i, tau_i = normalised age of window i, and
y*(tau) the known degradation curve (y*(0)=1, y*(1)=0):
    bearings   y*(tau) = 1 - tau^beta                    (Paris / power law)
    batteries  y*(tau) = (e^{-a tau^b} - e^{-a}) / (1 - e^{-a})   (stretched exp)

R1  "anchor" residual  (the form R1-6 itself suggests: residual between the
     predicted health and y*(tau;beta)) --

         L_anchor = (1/B) * sum_i ( p_i - y*(tau_i) )^2

     This is the standard physics-guided-regularisation PINN of the prognostics
     literature. It is *scale-committing*: for a label g the pointwise minimiser
     of  MSE(p, g(tau)) + lam * L_anchor  is

         g_lam(tau) = ( g(tau) + lam * y*(tau) ) / (1 + lam) ,

     i.e. a convex blend of the trained label and the physics curve. So an
     anchored PINN on the linear label is algebraically a shrinkage estimator
     that slides from the linear label (lam=0) to the physics curve (lam->inf).

R2  "equivariant" residual (a strictly fairer PINN; a *consistent* regulariser
     that does not move the optimum) --

         h_g = y* o g^{-1}   (label space -> health space, precomputed table,
                              differentiable piecewise-linear in torch)
         L_equiv = (1/B) * sum_i ( h_g(p_i) - y*(tau_i) )^2

     L_equiv = 0 exactly when p_i = g(tau_i), for ANY label g. It therefore
     re-weights the loss geometry without biasing the target, which removes the
     "the PINN was strawmanned because the anchor fights its own label" charge.
     For the linear label h(p) = 1 - (1-p)^beta, so
     L_equiv = mean( (tau^beta - (1-p)^beta)^2 ).

Both are swept over lam so the baseline is TUNED, not strawmanned. For arms with
the anchor residual we additionally report `rmse_tau_blend`: the label-invariant
error obtained by inverting the prediction through g_lam (the objective's actual
fixed point) rather than through the nominal label -- the most generous possible
reading of the PINN.

--------------------------------------------------------------------------------
STRUCTURAL FACT THAT DRIVES THE WHOLE RESULT (verified numerically in --scope
check, and consistent with E3's Corollary-1 check)
--------------------------------------------------------------------------------
With homoscedastic noise, sqrt(I(tau)) = |dy*/dtau|, so Theorem 1 gives
    g*(tau) = int_tau^1 |dy*/dt| dt / int_0^1 |dy*/dt| dt = y*(tau)
exactly, because y* is monotone with y*(0)=1, y*(1)=0. Hence in the submitted
paper's setting the FISHER LABEL IS THE PHYSICS CURVE. Consequences:
  * arm D (Fisher + anchor residual) is degenerate: the residual equals the data
    loss, so it only rescales the loss by (1+lam) -- adding a PINN term to the
    Fisher label is information-free.
  * arm B's fixed point g_lam converges to the Fisher label as lam -> inf, so a
    heavily regularised PINN *should* close the gap. It reaches by shrinkage,
    with a tuned hyper-parameter, what the Fisher label reaches exactly.
To get a NON-degenerate arm D we add a heteroscedastic block (Corollary 3,
sigma^2(tau) = s0^2 (1 + c tau^p), s0=0.02, c=64, p=2), where g*_het != y*.

--------------------------------------------------------------------------------
usage
    python e5_pinn.py --scope bearings --shard 0
    python e5_pinn.py --scope bearings --shard 1
    python e5_pinn.py --scope batteries
    python e5_pinn.py --scope check
    python e5_pinn.py --scope aggregate
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch

import fisher_lab as fl

PREFIX = "e5_"
T0 = time.time()

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
ARCH = "lstm"
EPOCHS = 60
BS = 32
LR = 5e-4
THREADS = 2
SEEDS = fl.SEEDS[:3]                       # [42, 7, 13] -- 3 seeds (budget)
TG = fl.TAU_FINE
BUDGET_S = 42 * 60

# heteroscedastic block (illustrative, taken from E3's strongest setting)
HET_S0, HET_C, HET_P = 0.02, 64.0, 2.0


def sigma2_het(t):
    return fl.sigma2_growing(t, HET_S0, HET_C, HET_P)


# --- run grid ---------------------------------------------------------------
# priority order: cheapest-to-interpret / most important first, so that a
# budget cut-off still leaves complete configs.
def cfg(arm, label, resid, lam):
    tag = arm if resid == "none" else f"{arm}_lam{lam:g}"
    return dict(cfg_id=tag, arm=arm, label=label, resid=resid, lam=float(lam))


CFGS_BEARING = [
    cfg("A", "linear", "none", 0.0),
    cfg("C", "fisher", "none", 0.0),
    cfg("B_anchor", "linear", "anchor", 1.0),
    cfg("B_anchor", "linear", "anchor", 0.1),
    cfg("B_anchor", "linear", "anchor", 10.0),
    cfg("D_anchor", "fisher", "anchor", 1.0),
    cfg("B_equiv", "linear", "equiv", 1.0),
    cfg("B_equiv", "linear", "equiv", 10.0),
    cfg("C_het", "fisher_het", "none", 0.0),
    cfg("D_het_anchor", "fisher_het", "anchor", 1.0),
]

CFGS_BATTERY = [
    cfg("A", "linear", "none", 0.0),
    cfg("C", "fisher", "none", 0.0),
    cfg("B_anchor", "linear", "anchor", 0.01),
    cfg("B_anchor", "linear", "anchor", 0.1),
    cfg("B_anchor", "linear", "anchor", 1.0),
    cfg("B_anchor", "linear", "anchor", 10.0),
    cfg("B_equiv", "linear", "equiv", 0.01),
    cfg("B_equiv", "linear", "equiv", 0.1),
    cfg("B_equiv", "linear", "equiv", 1.0),
    cfg("B_equiv", "linear", "equiv", 10.0),
    cfg("D_anchor", "fisher", "anchor", 0.1),
    cfg("D_anchor", "fisher", "anchor", 1.0),
    cfg("D_anchor", "fisher", "anchor", 10.0),
    cfg("C_het", "fisher_het", "none", 0.0),
    cfg("D_het_anchor", "fisher_het", "anchor", 0.1),
    cfg("D_het_anchor", "fisher_het", "anchor", 1.0),
    cfg("D_het_anchor", "fisher_het", "anchor", 10.0),
]

BEARING_SHARDS = {0: ["Bearing1_1", "Bearing3_1"],
                  1: ["Bearing1_2", "Bearing2_1", "Bearing2_2", "Bearing3_2"]}


# ===========================================================================
# torch helpers: differentiable piecewise-linear table + analytic y*
# ===========================================================================
def mono_table(p_grid, h_grid):
    """(p ascending, h) float32 torch tables for a monotone map p -> h."""
    p = np.asarray(p_grid, float)
    h = np.asarray(h_grid, float)
    o = np.argsort(p)
    p, h = p[o], h[o]
    up, inv = np.unique(np.round(p, 10), return_inverse=True)
    hs = np.zeros_like(up)
    cnt = np.zeros_like(up)
    np.add.at(hs, inv, h)
    np.add.at(cnt, inv, 1.0)
    hs = hs / np.maximum(cnt, 1.0)
    return (torch.tensor(up, dtype=torch.float32),
            torch.tensor(hs, dtype=torch.float32))


def torch_interp(x, xp, fp):
    lo, hi = float(xp[0]), float(xp[-1])
    xc = x.clamp(min=lo, max=hi)
    idx = torch.searchsorted(xp, xc.detach().contiguous(), right=True)
    idx = idx.clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    w = (xc - x0) / (x1 - x0 + 1e-12)
    return f0 + w * (f1 - f0)


def ystar_torch(kind, **kw):
    if kind == "power":
        beta = float(kw["beta"])
        return lambda t: 1.0 - torch.clamp(t, min=0.0) ** beta
    if kind == "battery":
        ab, b = float(kw["ab"]), float(kw["b"])
        e = math.exp(-ab)
        return lambda t: (torch.exp(-ab * torch.clamp(t, min=1e-9) ** b) - e) / (1.0 - e)
    raise ValueError(kind)


def make_phys_loss(resid, ystar_t, table=None):
    if resid == "anchor":
        return lambda p, t: torch.mean((p - ystar_t(t)) ** 2)
    if resid == "equiv":
        xp, fp = table
        return lambda p, t: torch.mean((torch_interp(p, xp, fp) - ystar_t(t)) ** 2)
    raise ValueError(resid)


# ===========================================================================
# per-unit setup
# ===========================================================================
def unit_setup(kind, phys_kw):
    """label fns / grids / torch y* / equivariance tables for one unit."""
    fns_h, grids_h = fl.standard_label_fns(kind, **phys_kw)
    fns_e, grids_e = fl.standard_label_fns(kind, sigma2=sigma2_het, **phys_kw)
    label_fns = dict(fns_h)
    label_fns["fisher_het"] = fns_e["fisher"]
    grids = dict(grids_h)
    grids["fisher_het"] = grids_e["fisher"]

    yt = ystar_torch(kind, **phys_kw)
    ystar_grid = grids["physics"]
    tables = {nm: mono_table(grids[nm], ystar_grid)
              for nm in ("linear", "fisher", "fisher_het")}
    return label_fns, grids, yt, tables


def blend_grid(grids, label, lam):
    return (grids[label] + lam * grids["physics"]) / (1.0 + lam)


# ===========================================================================
# one training run
# ===========================================================================
def run_one(unit, ds, grids, yt, tables, c, seed, meta):
    ploss = None
    if c["resid"] != "none":
        ploss = make_phys_loss(c["resid"], yt, tables.get(c["label"]))
    t = time.time()
    net = fl.train_net(ds["Xtr"], ds[f"{c['label']}_tr"], arch=ARCH, seed=seed,
                       epochs=EPOCHS, bs=BS, lr=LR,
                       physics_loss=ploss, lam=c["lam"],
                       tau_tr=ds["tau_tr"], threads=THREADS)
    dt = time.time() - t
    r = fl.evaluate(net, ds, c["label"], grids)

    # most generous inversion for anchored arms: through the objective's own
    # fixed point g_lam = (g + lam y*)/(1+lam)
    if c["resid"] == "anchor" and c["lam"] > 0:
        gl = blend_grid(grids, c["label"], c["lam"])
        th = fl.invert_label(r["pred"], gl, TG)
        rmse_tau_blend = fl.rmse(th, ds["tau_te"])
    else:
        rmse_tau_blend = r["rmse_tau"]

    row = dict(unit=unit, **meta, cfg_id=c["cfg_id"], arm=c["arm"],
               label=c["label"], resid=c["resid"], lam=c["lam"], seed=seed,
               rmse_label=r["rmse_label"], rmse_tau=r["rmse_tau"],
               rmse_tau_blend=rmse_tau_blend, mae_tau=r["mae_tau"],
               rmse_rul=r["rmse_rul"], rmse_own_target=r["rmse_own_target"],
               n_tr=len(ds["Xtr"]), n_te=len(ds["Xte"]), secs=dt)
    print(f"    {unit:<12} {c['cfg_id']:<18} seed={seed:<5} "
          f"rmse_label={r['rmse_label']:.4f}  rmse_tau={r['rmse_tau']:.4f}  "
          f"rmse_tau_blend={rmse_tau_blend:.4f}  ({dt:.0f}s)", flush=True)
    return row


def sweep(units, cfgs, out_name):
    """units: {name: dict(kind=..., phys_kw=..., signal=..., win=..., extra=...)}"""
    path = os.path.join(fl.RESULT_DIR, out_name)
    rows, done = [], 0
    prepared = {}
    for nm, u in units.items():
        label_fns, grids, yt, tables = unit_setup(u["kind"], u["phys_kw"])
        ds = fl.build_dataset(u["signal"], label_fns, u["win"], split=0.7,
                              extra=u["extra"])
        prepared[nm] = (ds, grids, yt, tables, u)

    stopped = None
    for c in cfgs:
        if time.time() - T0 > BUDGET_S:
            stopped = c["cfg_id"]
            print(f"  !! budget {BUDGET_S}s exhausted before {c['cfg_id']}",
                  flush=True)
            break
        for nm, (ds, grids, yt, tables, u) in prepared.items():
            for seed in SEEDS:
                rows.append(run_one(nm, ds, grids, yt, tables, c, seed,
                                    u["meta"]))
                done += 1
                pd.DataFrame(rows).to_csv(path, index=False)   # per-run persist
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  wrote {path}  ({done} runs, {time.time()-T0:.0f}s)"
          + (f"  STOPPED AT {stopped}" if stopped else ""), flush=True)
    return rows


# ===========================================================================
# scopes
# ===========================================================================
def load_bearing_units(names=None):
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond = fl.condition_median_beta(bearings)
    units = {}
    for nm in sorted(bearings):
        if names is not None and nm not in names:
            continue
        b = bearings[nm]
        beta = cond[b["cond"]]
        units[nm] = dict(kind="power", phys_kw=dict(beta=beta), signal=b["hi"],
                         win=fl.BEARING_WIN, extra="bearing",
                         meta=dict(group="bearing", cond=b["cond"],
                                   beta=beta, p2=np.nan))
    return units, cond


def load_battery_units():
    units = {}
    for cell in fl.BATTERY_CELLS:
        soh, _ = fl.load_battery_capacity(cell)
        fit = fl.fit_battery_params(soh)
        units[cell] = dict(kind="battery", phys_kw=dict(ab=fit["ab"], b=fit["b"]),
                           signal=soh, win=fl.BATTERY_WIN, extra="battery",
                           meta=dict(group="battery", cond=cell,
                                     beta=fit["ab"], p2=fit["b"]))
    return units


def scope_check():
    fl.banner("E5.0  structural check: is the Fisher label the physics curve?")
    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond = fl.condition_median_beta(bearings)
    rows = []
    for c in sorted(cond):
        beta = cond[c]
        g = fl.fisher_label(fl.y_power, TG, beta=beta)
        y = fl.y_power(TG, beta=beta)
        gh = fl.fisher_label(fl.y_power, TG, sigma2=sigma2_het, beta=beta)
        lin = fl.y_linear(TG)
        rows.append(dict(group="bearing", unit=f"cond{c}", beta=beta,
                         max_abs_fisher_minus_ystar=float(np.abs(g - y).max()),
                         l2_ystar_minus_linear=float(np.sqrt(np.mean((y - lin) ** 2))),
                         max_abs_fisher_het_minus_ystar=float(np.abs(gh - y).max()),
                         CVI=fl.compute_CVI(fl.y_power, fl.TAU, beta=beta)))
        print(f"  bearing cond {c}  beta={beta:.2f}   "
              f"max|g*-y*| = {np.abs(g - y).max():.3e}   "
              f"max|g*_het-y*| = {np.abs(gh - y).max():.4f}   "
              f"RMS|y*-linear| = {np.sqrt(np.mean((y-lin)**2)):.4f}")
    for cell in fl.BATTERY_CELLS:
        soh, _ = fl.load_battery_capacity(cell)
        fit = fl.fit_battery_params(soh)
        kw = dict(ab=fit["ab"], b=fit["b"])
        g = fl.fisher_label(fl.y_battery, TG, **kw)
        y = fl.y_battery(TG, **kw)
        gh = fl.fisher_label(fl.y_battery, TG, sigma2=sigma2_het, **kw)
        lin = fl.y_linear(TG)
        rows.append(dict(group="battery", unit=cell, beta=fit["ab"],
                         max_abs_fisher_minus_ystar=float(np.abs(g - y).max()),
                         l2_ystar_minus_linear=float(np.sqrt(np.mean((y - lin) ** 2))),
                         max_abs_fisher_het_minus_ystar=float(np.abs(gh - y).max()),
                         CVI=fl.compute_CVI(fl.y_battery, fl.TAU, **kw)))
        print(f"  {cell}  ab={fit['ab']:.2f} b={fit['b']:.2f}   "
              f"max|g*-y*| = {np.abs(g - y).max():.3e}   "
              f"max|g*_het-y*| = {np.abs(gh - y).max():.4f}   "
              f"RMS|y*-linear| = {np.sqrt(np.mean((y-lin)**2)):.4f}")

    print("\n  => with homoscedastic noise the Fisher label IS the (normalised)")
    print("     physics curve, so the anchor residual applied to the Fisher")
    print("     label reduces to the data loss (arm D is degenerate), and the")
    print("     anchored PINN on the linear label is shrinkage toward the")
    print("     Fisher label.")

    # how far does the anchored PINN's fixed point get toward the Fisher label?
    print("\n  distance of the PINN fixed point g_lam = (linear + lam y*)/(1+lam)")
    print("  to the Fisher label g* = y*   (RMS over tau, and over tau>=0.7):")
    srows = []
    for c in sorted(cond):
        beta = cond[c]
        y = fl.y_power(TG, beta=beta)
        lin = fl.y_linear(TG)
        m = TG >= 0.70
        for lam in (0.0, 0.01, 0.1, 1.0, 10.0, 100.0):
            gl = (lin + lam * y) / (1 + lam)
            d = float(np.sqrt(np.mean((gl - y) ** 2)))
            dt_ = float(np.sqrt(np.mean((gl[m] - y[m]) ** 2)))
            srows.append(dict(cond=c, beta=beta, lam=lam,
                              rms_glam_minus_fisher=d,
                              rms_glam_minus_fisher_testwin=dt_))
            print(f"    cond {c} beta={beta:.2f} lam={lam:>6g}  "
                  f"RMS={d:.4f}  RMS(tau>=0.7)={dt_:.4f}")
    fl.save_csv(pd.DataFrame(rows), PREFIX + "structural_check.csv")
    fl.save_csv(pd.DataFrame(srows), PREFIX + "blend_distance.csv")


def _filter(cfgs, keep):
    if not keep:
        return cfgs
    want = [s.strip() for s in keep.split(",")]
    by_id = {c["cfg_id"]: c for c in cfgs}
    return [by_id[w] for w in want if w in by_id]      # caller's order wins


def scope_bearings(shard, keep=None, tag=None, only=None):
    names = only.split(",") if only else BEARING_SHARDS[shard]
    fl.banner(f"E5  bearings shard {shard}: {names}")
    units, cond = load_bearing_units(names)
    for nm, u in units.items():
        print(f"  {nm}  beta={u['phys_kw']['beta']:.3f}  n={len(u['signal'])}")
    out = PREFIX + f"runs_bearings_{tag or ('shard' + str(shard))}.csv"
    sweep(units, _filter(CFGS_BEARING, keep), out)


def scope_batteries(keep=None):
    fl.banner("E5  batteries (fitted stretched-exponential parameters)")
    units = load_battery_units()
    for nm, u in units.items():
        print(f"  {nm}  ab={u['phys_kw']['ab']:.2f} b={u['phys_kw']['b']:.2f} "
              f"n={len(u['signal'])}")
    sweep(units, _filter(CFGS_BATTERY, keep), PREFIX + "runs_batteries.csv")


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def scope_aggregate():
    import glob
    fl.banner("E5  aggregation")
    files = sorted(glob.glob(os.path.join(fl.RESULT_DIR, PREFIX + "runs_*.csv")))
    print("  inputs:", [os.path.basename(f) for f in files])
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_raw = len(df)
    df = df.drop_duplicates(subset=["unit", "cfg_id", "seed"], keep="first")
    fl.save_csv(df, PREFIX + "runs_all.csv")
    print(f"  {len(df)} unique runs (of {n_raw} rows), "
          f"{df['secs'].sum()/60:.1f} min of training")

    METRICS = ["rmse_label", "rmse_tau", "rmse_tau_blend"]

    # ---- coverage matrix: which units have which configs, how many seeds ----
    fl.banner("E5  coverage (number of seeds per unit x config)", ch="-")
    cov = df.pivot_table(index="unit", columns="cfg_id", values="seed",
                         aggfunc="count").fillna(0).astype(int)
    print(cov.to_string())
    fl.save_csv(cov.reset_index(), PREFIX + "coverage.csv")

    # per unit x config
    per = (df.groupby(["group", "unit", "cfg_id", "arm", "lam"])[METRICS]
             .agg(["mean", "std", "count"]))
    per.columns = ["_".join(c) for c in per.columns]
    per = per.reset_index()
    fl.save_csv(per, PREFIX + "per_unit.csv")

    # group means: mean over units of the per-unit seed-mean, and pooled std
    grp_rows = []
    for (g, cid), sub in df.groupby(["group", "cfg_id"]):
        pu = sub.groupby("unit")[METRICS].mean()
        r = dict(group=g, cfg_id=cid, arm=sub["arm"].iloc[0],
                 lam=sub["lam"].iloc[0], n_units=len(pu), n_runs=len(sub))
        for m in METRICS:
            r[m + "_mean"] = float(pu[m].mean())
            r[m + "_std_across_units"] = float(pu[m].std(ddof=1)) if len(pu) > 1 else np.nan
            r[m + "_std_across_seeds"] = float(
                sub.groupby("unit")[m].std(ddof=1).mean())
        grp_rows.append(r)
    grp = pd.DataFrame(grp_rows).sort_values(["group", "arm", "lam"])
    fl.save_csv(grp, PREFIX + "group_means.csv")

    order = ["A", "B_anchor_lam0.01", "B_anchor_lam0.1", "B_anchor_lam1",
             "B_anchor_lam10", "B_equiv_lam0.01", "B_equiv_lam0.1",
             "B_equiv_lam1", "B_equiv_lam10", "C", "D_anchor_lam0.1",
             "D_anchor_lam1", "D_anchor_lam10", "C_het",
             "D_het_anchor_lam0.1", "D_het_anchor_lam1", "D_het_anchor_lam10"]

    summary = {}
    for g in sorted(df["group"].unique()):
        fl.banner(f"E5  GROUP MEANS — {g}  (mean over units of seed-mean; "
                  f"+- std across units)", ch="-")
        sub = grp[grp["group"] == g].set_index("cfg_id")
        print(f"  {'config':<22}{'rmse_label':>22}{'rmse_tau':>22}"
              f"{'rmse_tau_blend':>22}")
        for cid in order:
            if cid not in sub.index:
                continue
            r = sub.loc[cid]
            print(f"  {cid:<22}"
                  f"{r.rmse_label_mean:>10.4f} +-{r.rmse_label_std_across_units:<9.4f}"
                  f"{r.rmse_tau_mean:>10.4f} +-{r.rmse_tau_std_across_units:<9.4f}"
                  f"{r.rmse_tau_blend_mean:>10.4f} +-{r.rmse_tau_blend_std_across_units:<9.4f}")

        # headline comparisons
        def val(cid, m):
            return float(sub.loc[cid, m + "_mean"]) if cid in sub.index else np.nan

        A_l, A_t = val("A", "rmse_label"), val("A", "rmse_tau")
        C_l, C_t = val("C", "rmse_label"), val("C", "rmse_tau")
        bcands = [c for c in sub.index if c.startswith("B_")]
        best_B_label = min(bcands, key=lambda c: val(c, "rmse_label")) if bcands else None
        best_B_tau = min(bcands, key=lambda c: val(c, "rmse_tau")) if bcands else None
        best_B_tau_bl = min(bcands, key=lambda c: val(c, "rmse_tau_blend")) if bcands else None
        dcands = [c for c in sub.index if c.startswith("D_anchor")]
        best_D_label = min(dcands, key=lambda c: val(c, "rmse_label")) if dcands else None
        best_D_tau = min(dcands, key=lambda c: val(c, "rmse_tau")) if dcands else None

        print(f"\n  A (linear+MSE)          rmse_label={A_l:.4f}  rmse_tau={A_t:.4f}")
        print(f"  C (Fisher+MSE)          rmse_label={C_l:.4f}  rmse_tau={C_t:.4f}")
        print(f"  C vs A                  label {fl.improvement(A_l, C_l):+.1f}%   "
              f"tau {fl.improvement(A_t, C_t):+.1f}%")
        if best_B_label:
            print(f"  best PINN on rmse_label : {best_B_label}  "
                  f"{val(best_B_label,'rmse_label'):.4f}  "
                  f"({fl.improvement(A_l, val(best_B_label,'rmse_label')):+.1f}% vs A, "
                  f"{fl.improvement(C_l, val(best_B_label,'rmse_label')):+.1f}% vs C)")
            print(f"  best PINN on rmse_tau   : {best_B_tau}  "
                  f"{val(best_B_tau,'rmse_tau'):.4f}  "
                  f"({fl.improvement(A_t, val(best_B_tau,'rmse_tau')):+.1f}% vs A, "
                  f"{fl.improvement(C_t, val(best_B_tau,'rmse_tau')):+.1f}% vs C)")
            print(f"  best PINN, generous inv : {best_B_tau_bl}  "
                  f"rmse_tau_blend={val(best_B_tau_bl,'rmse_tau_blend'):.4f}  "
                  f"({fl.improvement(C_t, val(best_B_tau_bl,'rmse_tau_blend')):+.1f}% vs C's rmse_tau)")
        if best_D_label:
            print(f"  best combination (D)    : {best_D_label} label="
                  f"{val(best_D_label,'rmse_label'):.4f} | {best_D_tau} tau="
                  f"{val(best_D_tau,'rmse_tau'):.4f}  "
                  f"(vs C: label {fl.improvement(C_l, val(best_D_label,'rmse_label')):+.1f}%, "
                  f"tau {fl.improvement(C_t, val(best_D_tau,'rmse_tau')):+.1f}%)")
        summary[g] = dict(
            A_rmse_label=A_l, A_rmse_tau=A_t, C_rmse_label=C_l, C_rmse_tau=C_t,
            C_vs_A_label_pct=fl.improvement(A_l, C_l),
            C_vs_A_tau_pct=fl.improvement(A_t, C_t),
            best_B_on_label=best_B_label,
            best_B_rmse_label=val(best_B_label, "rmse_label") if best_B_label else None,
            best_B_on_tau=best_B_tau,
            best_B_rmse_tau=val(best_B_tau, "rmse_tau") if best_B_tau else None,
            best_B_on_tau_blend=best_B_tau_bl,
            best_B_rmse_tau_blend=val(best_B_tau_bl, "rmse_tau_blend") if best_B_tau_bl else None,
            best_D_on_label=best_D_label,
            best_D_rmse_label=val(best_D_label, "rmse_label") if best_D_label else None,
            best_D_on_tau=best_D_tau,
            best_D_rmse_tau=val(best_D_tau, "rmse_tau") if best_D_tau else None,
            all_configs={cid: {m: val(cid, m) for m in METRICS}
                         for cid in sub.index},
        )

    # per-unit table printed for the record
    for g in sorted(df["group"].unique()):
        fl.banner(f"E5  PER-UNIT (mean +- std over {len(SEEDS)} seeds) — {g}", ch="-")
        sub = df[df["group"] == g]
        for unit, su in sub.groupby("unit"):
            print(f"  {unit}")
            t = su.groupby("cfg_id")[METRICS].agg(["mean", "std"])
            for cid in order:
                if cid not in t.index:
                    continue
                r = t.loc[cid]
                print(f"     {cid:<22}"
                      f"label {r[('rmse_label','mean')]:.4f}+-{r[('rmse_label','std')]:.4f}   "
                      f"tau {r[('rmse_tau','mean')]:.4f}+-{r[('rmse_tau','std')]:.4f}   "
                      f"tau_blend {r[('rmse_tau_blend','mean')]:.4f}+-{r[('rmse_tau_blend','std')]:.4f}")

    # paired per-unit win counts, B vs C
    fl.banner("E5  paired per-unit comparison: does the tuned PINN beat Fisher?", ch="-")
    pair_rows = []
    for (g, unit), su in df.groupby(["group", "unit"]):
        m = su.groupby("cfg_id")[METRICS].mean()
        if "C" not in m.index:
            continue
        bs = [c for c in m.index if c.startswith("B_")]
        if not bs:
            continue
        for met in METRICS:
            bb = m.loc[bs, met].idxmin()
            pair_rows.append(dict(group=g, unit=unit, metric=met,
                                  A=float(m.loc["A", met]) if "A" in m.index else np.nan,
                                  C=float(m.loc["C", met]),
                                  best_B_cfg=bb, best_B=float(m.loc[bb, met]),
                                  PINN_beats_Fisher=bool(m.loc[bb, met] < m.loc["C", met])))
    pdf_ = pd.DataFrame(pair_rows)
    fl.save_csv(pdf_, PREFIX + "paired_bestB_vs_C.csv")
    for (g, met), su in pdf_.groupby(["group", "metric"]):
        w = int(su["PINN_beats_Fisher"].sum())
        print(f"  {g:<8} {met:<16} tuned PINN beats Fisher on {w}/{len(su)} units")
        summary.setdefault(g, {})[f"pinn_beats_fisher_units_{met}"] = f"{w}/{len(su)}"

    # ---------------------------------------------------------------
    # matched (common-subset) comparison: only units that carry ALL of the
    # headline configs, so group means are apples-to-apples
    # ---------------------------------------------------------------
    fl.banner("E5  MATCHED comparison on the common unit subset", ch="-")
    TIERS = [
        ("T1_threeway", ["A", "C", "B_anchor_lam1"]),
        ("T2_tuned", ["A", "C", "B_anchor_lam0.1", "B_anchor_lam1",
                      "B_anchor_lam10"]),
        ("T3_full", ["A", "C", "B_anchor_lam0.1", "B_anchor_lam1",
                     "B_anchor_lam10", "D_anchor_lam1", "B_equiv_lam1",
                     "C_het", "D_het_anchor_lam1"]),
    ]
    matched = {}
    for g in sorted(df["group"].unique()):
      for tname, tier in TIERS:
        sub = df[df["group"] == g]
        want = [c for c in tier if c in set(sub["cfg_id"])]
        if len(want) < 3:
            continue
        cnt = sub.pivot_table(index="unit", columns="cfg_id", values="seed",
                              aggfunc="count").fillna(0)
        keep_units = [u for u in cnt.index
                      if all(cnt.loc[u].get(c, 0) >= len(SEEDS) for c in want)]
        key = f"{g}::{tname}"
        print(f"\n  {key}: {len(keep_units)} matched units {keep_units}")
        print(f"     configs: {want}")
        if not keep_units:
            continue
        g = g  # keep name for records
        m = sub[sub["unit"].isin(keep_units)]
        pu = m.groupby(["cfg_id", "unit"])[METRICS].mean().reset_index()
        tab = pu.groupby("cfg_id")[METRICS].agg(["mean", "std"])
        print(f"     {'config':<22}{'rmse_label':>20}{'rmse_tau':>20}"
              f"{'rmse_tau_blend':>20}")
        rows_m = []
        for c in want:
            r = tab.loc[c]
            print(f"     {c:<22}"
                  f"{r[('rmse_label','mean')]:>9.4f} +-{r[('rmse_label','std')]:<8.4f}"
                  f"{r[('rmse_tau','mean')]:>9.4f} +-{r[('rmse_tau','std')]:<8.4f}"
                  f"{r[('rmse_tau_blend','mean')]:>9.4f} +-{r[('rmse_tau_blend','std')]:<8.4f}")
            rows_m.append(dict(group=g, cfg_id=c, n_units=len(keep_units),
                               **{f"{mm}_{s}": float(r[(mm, s)])
                                  for mm in METRICS for s in ("mean", "std")}))
        matched[key] = dict(units=keep_units, configs=want,
                            table={c: {mm: float(tab.loc[c, (mm, "mean")])
                                       for mm in METRICS} for c in want})
        fl.save_csv(pd.DataFrame(rows_m), PREFIX + f"matched_{g}_{tname}.csv")

        # explicit answers on the matched subset
        T = matched[key]["table"]
        bs_ = [c for c in want if c.startswith("B_")]
        if "A" in T and "C" in T and bs_:
            for met in METRICS:
                bb = min(bs_, key=lambda c: T[c][met])
                print(f"     [{met}] A={T['A'][met]:.4f}  C={T['C'][met]:.4f}  "
                      f"bestPINN={bb} {T[bb][met]:.4f}   "
                      f"gap closed by PINN = "
                      f"{100*(T['A'][met]-T[bb][met])/(T['A'][met]-T['C'][met]+1e-12):.1f}%"
                      f"  (of the A->C gap)")
                matched[key][f"gap_closed_pct_{met}"] = float(
                    100 * (T["A"][met] - T[bb][met]) / (T["A"][met] - T["C"][met] + 1e-12))
                matched[key][f"best_pinn_{met}"] = bb
    summary["_matched"] = matched

    summary["_config"] = dict(arch=ARCH, epochs=EPOCHS, bs=BS, lr=LR,
                              seeds=SEEDS, het=dict(s0=HET_S0, c=HET_C, p=HET_P),
                              residual_anchor="mean((pred - y*(tau))^2)",
                              residual_equiv="mean((h_g(pred) - y*(tau))^2), "
                                             "h_g = y* o g^{-1}",
                              blend_fixed_point="g_lam = (g + lam y*)/(1+lam)",
                              n_runs=int(len(df)))
    fl.save_json(summary, PREFIX + "summary.json")

    make_figure(df, grp)
    print("\nDone.", flush=True)


def make_figure(df, grp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (a) the PINN's implied target slides from linear to Fisher
    beta = 6.0
    y = fl.y_power(TG, beta=beta)
    lin = fl.y_linear(TG)
    ax[0, 0].plot(TG, lin, "k--", lw=1.6, label=r"linear label $1-\tau$")
    for lam, col in zip([0.1, 1.0, 10.0], ["#4c72b0", "#dd8452", "#55a868"]):
        ax[0, 0].plot(TG, (lin + lam * y) / (1 + lam), color=col, lw=1.4,
                      label=rf"PINN fixed point $\lambda={lam:g}$")
    ax[0, 0].plot(TG, y, "r-", lw=2.0, label=r"Fisher label $g^*=y^*$")
    ax[0, 0].axvspan(0.70, 1.0, color="grey", alpha=0.15)
    ax[0, 0].set_xlabel(r"$\tau$")
    ax[0, 0].set_ylabel("label value")
    ax[0, 0].set_title(rf"(a) anchored PINN is shrinkage toward $g^*$ ($\beta$={beta:g})")
    ax[0, 0].legend(fontsize=7)

    # (b)/(c) group means
    for k, (g, a) in enumerate(zip(["bearing", "battery"], [ax[0, 1], ax[1, 0]])):
        sub = grp[grp["group"] == g]
        if not len(sub):
            a.set_visible(False)
            continue
        cid = list(sub["cfg_id"])
        x = np.arange(len(cid))
        a.bar(x - 0.2, sub["rmse_label_mean"], 0.4, yerr=sub["rmse_label_std_across_units"],
              label="rmse_label (paper metric)", color="#4c72b0", capsize=2)
        a.bar(x + 0.2, sub["rmse_tau_mean"], 0.4, yerr=sub["rmse_tau_std_across_units"],
              label=r"rmse_$\tau$ (label-invariant)", color="#c44e52", capsize=2)
        a.set_xticks(x)
        a.set_xticklabels(cid, rotation=75, fontsize=6)
        a.set_ylabel("RMSE")
        a.set_title(f"({'bc'[k]}) {g}s — group mean over units")
        a.legend(fontsize=7)

    # (d) lambda sweep, bearings
    a = ax[1, 1]
    sub = grp[grp["group"] == "bearing"]
    for arm, col, mk in [("B_anchor", "#4c72b0", "o"), ("B_equiv", "#55a868", "s")]:
        s = sub[sub["arm"] == arm].sort_values("lam")
        if len(s):
            a.plot(s["lam"], s["rmse_tau_mean"], mk + "-", color=col,
                   label=rf"{arm} rmse_$\tau$")
            a.plot(s["lam"], s["rmse_tau_blend_mean"], mk + "--", color=col,
                   alpha=0.6, label=rf"{arm} rmse_$\tau$ (generous inv.)")
    for cid, col, ls in [("A", "k", ":"), ("C", "r", "-")]:
        s = sub[sub["cfg_id"] == cid]
        if len(s):
            a.axhline(float(s["rmse_tau_mean"].iloc[0]), color=col, ls=ls,
                      lw=1.4, label=f"{cid} rmse_tau")
    a.set_xscale("log")
    a.set_xlabel(r"physics-loss weight $\lambda$")
    a.set_ylabel(r"rmse_$\tau$")
    a.set_title(r"(d) tuning the PINN — bearings")
    a.legend(fontsize=7)

    fig.tight_layout()
    p = os.path.join(fl.FIG_DIR, PREFIX + "pinn.pdf")
    fig.savefig(p)
    print(f"  figure -> {p}")


# ===========================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", required=True,
                    choices=["check", "bearings", "batteries", "aggregate"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--cfgs", default=None, help="comma list of cfg_id to keep")
    ap.add_argument("--only", default=None, help="comma list of bearing names")
    ap.add_argument("--tag", default=None, help="output-file tag")
    ap.add_argument("--budget", type=float, default=None, help="seconds")
    a = ap.parse_args()
    if a.budget:
        BUDGET_S = a.budget
    if a.scope == "check":
        scope_check()
    elif a.scope == "bearings":
        scope_bearings(a.shard, keep=a.cfgs, tag=a.tag, only=a.only)
    elif a.scope == "batteries":
        scope_batteries(keep=a.cfgs)
    else:
        scope_aggregate()
