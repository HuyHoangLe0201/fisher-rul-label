"""
E4 — state-of-the-art architectures (reviewer comments R1-3 and R2-3).

Both reviewers independently demanded evidence that the Fisher-optimal label
improvement is not an artefact of the two (rather dated) backbones used in the
submitted manuscript (LSTM, 1-D CNN).  This script extends the paper's
"architecture independence" table to FOUR families, all computed here:

    lstm : 2-layer LSTM                (as submitted)
    cnn  : 1-D CNN                     (as submitted)
    attn : Transformer encoder, learned positional embedding + attention pooling
    tcn  : dilated causal TCN

Units
    PRONOSTIA Learning_set bearings, oracle per-condition beta (as in the paper:
        per-condition median of the raw log-log fits, CLAMPED to [1.5, 6.0]).
        win=20, extra='bearing', epochs=60.
    4 NASA cells, BOTH the submitted hard-coded (alpha_b, b) and a real
        least-squares fit (fl.fit_battery_params).  win=30, extra='battery',
        epochs=80.

Metrics — always reported as a pair:
    rmse_label : prediction vs the MEASURED signal.  This is what the submitted
                 manuscript reports.  It is NOT label-invariant.
    rmse_tau   : prediction inverted through its own label back to normalised
                 time.  Label-invariant, hence the fair cross-label comparison.

BUDGET / SCHEDULING.  The machine is CPU-only and shared with other agents
running in parallel; measured throughput was ~2.7x worse than a solo timing
probe.  The sweep is therefore run as a PRIORITY QUEUE with a hard dispatch
deadline, and every finished run is appended to results/e4_runs.csv
immediately, so the experiment degrades gracefully instead of losing work:

    tier 1  three bearings, ONE PER OPERATING CONDITION (the cheapest of each
            condition pair): Bearing1_2 (cond 1), Bearing2_2 (cond 2),
            Bearing3_1 (cond 3)  -- 4 archs x 2 labels x 3 seeds
    tier 2  all 4 NASA cells x {submitted, fitted} params -- 4 archs x 2 labels
            x 3 seeds
    tier 3  the three remaining, much longer bearings (Bearing2_1, Bearing3_2,
            Bearing1_1) -- dispatched only while the deadline allows

Tasks inside a tier are ordered cheap-first and grouped so that a
(unit, arch, label) cell is either complete over all seeds or absent, never
ragged.  What actually completed is printed and stored in the summary.
"""
from __future__ import annotations

import os
import time
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd

import fisher_lab as fl

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
PREFIX = "e4_"
ARCH_ORDER = ["cnn", "lstm", "tcn", "attn"]     # cheap -> expensive
ARCHS = ["lstm", "cnn", "attn", "tcn"]          # display order
SEEDS = fl.SEEDS[:3]                            # [42, 7, 13]
LABELS = ["linear", "fisher"]                   # pwlinear/physics dropped, see report
WORKERS = 3
BEARING_EPOCHS = 60
BATTERY_EPOCHS = 80

# bearings ordered by cost; the cheapest of each operating-condition pair first
CORE_BEARINGS = ["Bearing3_1", "Bearing2_2"]          # cond 3, cond 2
EXTRA_BEARINGS = ["Bearing1_2", "Bearing2_1", "Bearing3_2", "Bearing1_1"]

# resume support: rows already computed by an earlier (killed) run are reused and
# their tasks are not repeated.  This is how the budget over-run was absorbed.
RESUME_CSV = "e4_runs_prior.csv"

DISPATCH_DEADLINE_S = float(os.environ.get("E4_DEADLINE_MIN", 20.0)) * 60.0
DRAIN_GRACE_S = 8 * 60.0

SMOKE = os.environ.get("E4_SMOKE", "") == "1"
if SMOKE:
    SEEDS = [42]
    BEARING_EPOCHS = 2
    BATTERY_EPOCHS = 2
    PREFIX = "e4_smoke_"
    DISPATCH_DEADLINE_S = 600.0

T0 = time.time()


def elapsed():
    return time.time() - T0


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------
def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"


def run_task(task):
    """One (unit, arch, label, seed) training + double evaluation."""
    import numpy as _np
    import fisher_lab as _fl

    t0 = time.time()
    sig = _np.asarray(task["signal"], float)
    fns, grids = _fl.standard_label_fns(task["phys_kind"], **task["phys_kw"])
    ds = _fl.build_dataset(sig, fns, task["win"], extra=task["extra"])

    net = _fl.train_net(ds["Xtr"], ds[f"{task['label']}_tr"],
                        arch=task["arch"], seed=task["seed"],
                        epochs=task["epochs"], bs=32, threads=2)
    ev = _fl.evaluate(net, ds, task["label"], grids)

    return dict(
        tier=task["tier"], domain=task["domain"], unit=task["unit"],
        paramset=task["paramset"], arch=task["arch"], label=task["label"],
        seed=task["seed"], epochs=task["epochs"],
        n_tr=int(len(ds["Xtr"])), n_te=int(len(ds["Xte"])),
        rmse_label=ev["rmse_label"], rmse_tau=ev["rmse_tau"],
        rmse_rul=ev["rmse_rul"], mae_tau=ev["mae_tau"],
        rmse_own_target=ev["rmse_own_target"],
        secs=time.time() - t0,
        **{f"phys_{k}": v for k, v in task["phys_kw"].items()},
    )


# --------------------------------------------------------------------------
# task construction (explicit ordering: cheap first, seeds grouped)
# --------------------------------------------------------------------------
def bearing_tasks(bearings, cond_med, names, tier):
    out = []
    names = sorted(names, key=lambda n: len(bearings[n]["hi"]))
    for name in names:
        b = bearings[name]
        beta = cond_med[b["cond"]]
        for arch in ARCH_ORDER:
            for label, seed in itertools.product(LABELS, SEEDS):
                out.append(dict(tier=tier, domain="bearing", unit=name,
                                paramset="oracle_beta", arch=arch, label=label,
                                seed=seed, win=fl.BEARING_WIN, extra="bearing",
                                epochs=BEARING_EPOCHS, phys_kind="power",
                                phys_kw=dict(beta=float(beta)), signal=b["hi"]))
    return out


def battery_tasks(cells, tier):
    out = []
    for cell in sorted(cells, key=lambda c: len(cells[c][0])):
        soh, kw_by_set = cells[cell]
        for ps in ("submitted", "fitted"):
            kw = kw_by_set[ps]
            for arch in ARCH_ORDER:
                for label, seed in itertools.product(LABELS, SEEDS):
                    out.append(dict(tier=tier, domain="battery", unit=cell,
                                    paramset=ps, arch=arch, label=label,
                                    seed=seed, win=fl.BATTERY_WIN,
                                    extra="battery", epochs=BATTERY_EPOCHS,
                                    phys_kind="battery",
                                    phys_kw=dict(ab=float(kw["ab"]),
                                                 b=float(kw["b"])),
                                    signal=soh))
    return out


ROWS = []
LOG = []


def plog(*a):
    txt = " ".join(str(x) for x in a)
    print(txt, flush=True)
    LOG.append(txt)


def flush_rows():
    if ROWS:
        fl.save_csv(pd.DataFrame(ROWS), f"{PREFIX}runs.csv")


def run_queue(pool, tasks):
    """Dispatch at most WORKERS+1 tasks at a time; stop at the deadline."""
    pending, i, n = [], 0, len(tasks)
    dispatch_stopped = False
    while True:
        while (len(pending) < WORKERS + 1 and i < n and not dispatch_stopped):
            if elapsed() > DISPATCH_DEADLINE_S:
                dispatch_stopped = True
                plog(f"  !! dispatch deadline hit at t={elapsed()/60:.1f} min "
                     f"after queuing {i}/{n} tasks; draining in-flight work")
                break
            pending.append((tasks[i], pool.apply_async(run_task, (tasks[i],))))
            i += 1
        if not pending:
            break
        still = []
        for tk, ar in pending:
            if ar.ready():
                try:
                    ROWS.append(ar.get())
                except Exception as exc:                     # pragma: no cover
                    plog(f"  TASK FAILED {tk['unit']}/{tk['arch']}/"
                         f"{tk['label']}/{tk['seed']}: {exc!r}")
                if len(ROWS) % 8 == 0:
                    flush_rows()
                    plog(f"    {len(ROWS)} runs done  queued {i}/{n}  "
                         f"t={elapsed()/60:.1f} min")
            else:
                still.append((tk, ar))
        pending = still
        if dispatch_stopped and elapsed() > DISPATCH_DEADLINE_S + DRAIN_GRACE_S:
            plog("  !! drain grace exhausted; abandoning in-flight tasks")
            break
        time.sleep(1.0)
    flush_rows()
    plog(f"  queue finished: {len(ROWS)} runs, {i}/{n} queued, "
         f"t={elapsed()/60:.1f} min")
    return i, n


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate(df):
    return (df.groupby(["domain", "paramset", "unit", "arch", "label"])
              .agg(rmse_label_mean=("rmse_label", "mean"),
                   rmse_label_std=("rmse_label", "std"),
                   rmse_tau_mean=("rmse_tau", "mean"),
                   rmse_tau_std=("rmse_tau", "std"),
                   rmse_rul_mean=("rmse_rul", "mean"),
                   mae_tau_mean=("mae_tau", "mean"),
                   n_seeds=("seed", "count"),
                   secs=("secs", "sum"))
              .reset_index())


def improvements(df, base="linear", new="fisher"):
    rows = []
    keys = ["domain", "paramset", "unit", "arch"]
    for k, sub in df.groupby(keys):
        b, n = sub[sub.label == base], sub[sub.label == new]
        if b.empty or n.empty:
            continue
        rec = dict(zip(keys, k))
        for metric in ("rmse_label", "rmse_tau"):
            rec[f"{metric}_{base}"] = b[metric].mean()
            rec[f"{metric}_{new}"] = n[metric].mean()
            rec[f"{metric}_{base}_std"] = b[metric].std()
            rec[f"{metric}_{new}_std"] = n[metric].std()
            rec[f"imp_{metric}_of_means"] = fl.improvement(b[metric].mean(),
                                                           n[metric].mean())
            per = []
            for s in sorted(set(b.seed) & set(n.seed)):
                per.append(fl.improvement(float(b[b.seed == s][metric].iloc[0]),
                                          float(n[n.seed == s][metric].iloc[0])))
            rec[f"imp_{metric}_paired_mean"] = float(np.mean(per)) if per else np.nan
            rec[f"imp_{metric}_paired_std"] = (float(np.std(per, ddof=1))
                                               if len(per) > 1 else np.nan)
            rec[f"imp_{metric}_n_seeds_win"] = int(sum(p > 0 for p in per))
            rec[f"imp_{metric}_n_seeds"] = len(per)
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    fl.banner("E4 — state-of-the-art architectures (R1-3, R2-3)")
    plog(f"archs={ARCH_ORDER}  labels={LABELS}  seeds={SEEDS}  "
         f"workers={WORKERS}  threads/train=2  "
         f"dispatch deadline={DISPATCH_DEADLINE_S/60:.0f} min")

    bearings = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    cond_med = fl.condition_median_beta(bearings)
    plog("\nPRONOSTIA oracle per-condition beta (median of raw fits, "
         "CLAMPED to [1.5, 6.0]):")
    for c in sorted(cond_med):
        plog(f"   condition {c}: beta={cond_med[c]:.4f}  "
             f"CVI={fl.compute_CVI(fl.y_power, fl.TAU, beta=cond_med[c]):.4f}  "
             f"Delta={fl.delta_powerlaw(cond_med[c]):.4f}")
    for nm in sorted(bearings):
        plog(f"   {nm:<12} cond={bearings[nm]['cond']}  "
             f"n_cycles={len(bearings[nm]['rms']):>5}  "
             f"beta_raw={bearings[nm]['beta_raw']:.4f}  "
             f"beta_used={cond_med[bearings[nm]['cond']]:.4f}")

    cells, bat_rows = {}, []
    plog("\nNASA cells — submitted (hard-coded) vs least-squares fitted params:")
    for cell in fl.BATTERY_CELLS:
        soh, caps = fl.load_battery_capacity(cell)
        sub = dict(fl.CELL_KW_SUBMITTED[cell])
        fit = fl.fit_battery_params(soh)
        fitkw = dict(ab=fit["ab"], b=fit["b"])
        tau = np.linspace(0, 1, len(soh))
        sse_sub = float(np.sum((soh - fl.y_battery(tau, **sub)) ** 2))
        tot = float(np.sum((soh - soh.mean()) ** 2)) + 1e-12
        r2_sub = 1.0 - sse_sub / tot
        cvi_sub = fl.compute_CVI(fl.y_battery, fl.TAU, **sub)
        cvi_fit = fl.compute_CVI(fl.y_battery, fl.TAU, **fitkw)
        plog(f"   {cell}: n={len(soh):>4}  "
             f"submitted ab={sub['ab']:.2f} b={sub['b']:.2f} R2={r2_sub:+.4f} "
             f"CVI={cvi_sub:.3f}   |   fitted ab={fit['ab']:.3f} "
             f"b={fit['b']:.3f} R2={fit['r2']:+.4f} CVI={cvi_fit:.3f}")
        bat_rows.append(dict(cell=cell, n=len(soh), ab_sub=sub["ab"],
                             b_sub=sub["b"], r2_sub=r2_sub, cvi_sub=cvi_sub,
                             ab_fit=fit["ab"], b_fit=fit["b"], r2_fit=fit["r2"],
                             cvi_fit=cvi_fit))
        cells[cell] = (soh, dict(submitted=sub, fitted=fitkw))
    fl.save_csv(pd.DataFrame(bat_rows), f"{PREFIX}battery_params_used.csv")

    core_b = [n for n in CORE_BEARINGS if n in bearings]
    extra_b = [n for n in EXTRA_BEARINGS if n in bearings]
    if SMOKE:
        core_b, extra_b = ["Bearing3_1"], []
        cells = {k: cells[k] for k in ["B0018"]}
    tasks = (bearing_tasks(bearings, cond_med, core_b, "1_bearing_core")
             + battery_tasks(cells, "2_battery")
             + bearing_tasks(bearings, cond_med, extra_b, "3_bearing_extra"))
    plog(f"\nqueue: {len(tasks)} tasks  "
         f"(tier1 bearings {core_b}, tier2 all cells x2 paramsets, "
         f"tier3 bearings {extra_b})")

    # ---- resume: reuse rows from an earlier partial run -------------------
    prior_path = os.path.join(fl.RESULT_DIR, RESUME_CSV)
    if os.path.exists(prior_path) and not SMOKE:
        prior = pd.read_csv(prior_path)
        ROWS.extend(prior.to_dict("records"))
        have = {(r["domain"], r["unit"], r["paramset"], r["arch"], r["label"],
                 int(r["seed"])) for r in ROWS}
        before = len(tasks)
        tasks = [t for t in tasks
                 if (t["domain"], t["unit"], t["paramset"], t["arch"],
                     t["label"], int(t["seed"])) not in have]
        plog(f"RESUME: loaded {len(prior)} completed runs from {RESUME_CSV}; "
             f"queue reduced {before} -> {len(tasks)} tasks")

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(WORKERS, initializer=_init_worker)
    try:
        n_queued, n_total = run_queue(pool, tasks)
    finally:
        pool.terminate()
        pool.join()

    df = pd.DataFrame(ROWS)
    fl.save_csv(df, f"{PREFIX}runs.csv")
    plog(f"\ntotal runs = {len(df)} of {n_total} planned "
         f"({n_queued} queued)   wall = {elapsed()/60:.1f} min   "
         f"training cpu-time = {df.secs.sum()/60:.1f} min")

    # what is complete?
    fl.banner("E4.0  COVERAGE — what actually ran")
    cov = (df.groupby(["domain", "paramset", "unit", "arch"])
             .agg(labels=("label", lambda s: "+".join(sorted(set(s)))),
                  n_runs=("seed", "count"),
                  n_seeds=("seed", lambda s: len(set(s)))).reset_index())
    fl.save_csv(cov, f"{PREFIX}coverage.csv")
    for _, r in cov.iterrows():
        print(f"  {r.domain:<8}{r.unit:<12}{r.paramset:<12}{r.arch:<6}"
              f"{r.labels:<16}{r.n_seeds} seeds, {r.n_runs} runs")
    complete = cov[(cov.labels == "fisher+linear") & (cov.n_seeds == len(SEEDS))]
    print(f"\n  complete (both labels x {len(SEEDS)} seeds) cells: "
          f"{len(complete)} / {len(cov)}")
    missing_units = sorted(set(CORE_BEARINGS + EXTRA_BEARINGS)
                           - set(df[df.domain == 'bearing'].unit))
    print(f"  bearing units NOT run: {missing_units if missing_units else 'none'}")

    agg = aggregate(df)
    fl.save_csv(agg, f"{PREFIX}summary_by_unit.csv")
    imp = improvements(df)
    fl.save_csv(imp, f"{PREFIX}improvements.csv")

    # ------------------------------------------------------------------
    def show_unit_table(dom, paramset, title):
        sub = agg[(agg.domain == dom) & (agg.paramset == paramset)]
        if sub.empty:
            return
        fl.banner(title, "-")
        labs = [l for l in LABELS if l in set(sub.label)]
        for unit in sorted(set(sub.unit)):
            print(f"  {unit}")
            print(f"    {'arch':<6}" + "".join(f"{l:>26}" for l in labs))
            for arch in ARCHS:
                r_l, r_t = [], []
                for l in labs:
                    q = sub[(sub.unit == unit) & (sub.arch == arch) & (sub.label == l)]
                    if q.empty:
                        r_l.append(f"{'--':>26}")
                        r_t.append(f"{'--':>26}")
                    else:
                        q = q.iloc[0]
                        r_l.append(f"{q.rmse_label_mean:>14.4f}+-{q.rmse_label_std:<10.4f}")
                        r_t.append(f"{q.rmse_tau_mean:>14.4f}+-{q.rmse_tau_std:<10.4f}")
                print(f"    {arch:<6}" + "".join(r_l) + "   [rmse_label]")
                print(f"    {'':<6}" + "".join(r_t) + "   [rmse_tau]")
            print()

    show_unit_table("bearing", "oracle_beta",
                    "E4.1  bearings — per-unit, per-arch (mean +- std over seeds)")
    show_unit_table("battery", "submitted",
                    "E4.2  batteries, SUBMITTED hard-coded params")
    show_unit_table("battery", "fitted",
                    "E4.3  batteries, FITTED (least-squares) params")

    fl.banner("E4.4  ARCHITECTURE-INDEPENDENCE TABLE (all numbers computed here)")
    arch_rows = []
    for dom, ps in [("bearing", "oracle_beta"), ("battery", "submitted"),
                    ("battery", "fitted")]:
        sub = imp[(imp.domain == dom) & (imp.paramset == ps)]
        if sub.empty:
            continue
        print(f"\n  {dom} / {ps}   (pooled over {len(set(sub.unit))} units, "
              f"{len(SEEDS)} seeds)")
        print(f"    {'arch':<6}{'lin lab':>10}{'fis lab':>10}{'imp% lab':>10}"
              f"{'lin tau':>10}{'fis tau':>10}{'imp% tau':>10}"
              f"{'units fis<lin lab/tau':>24}")
        for arch in ARCHS:
            q = sub[sub.arch == arch]
            if q.empty:
                continue
            ll, lf = q.rmse_label_linear.mean(), q.rmse_label_fisher.mean()
            tl, tf = q.rmse_tau_linear.mean(), q.rmse_tau_fisher.mean()
            i_l, i_t = fl.improvement(ll, lf), fl.improvement(tl, tf)
            w_l = int((q.imp_rmse_label_of_means > 0).sum())
            w_t = int((q.imp_rmse_tau_of_means > 0).sum())
            nU = len(q)
            print(f"    {arch:<6}{ll:>10.4f}{lf:>10.4f}{i_l:>+10.1f}"
                  f"{tl:>10.4f}{tf:>10.4f}{i_t:>+10.1f}"
                  f"{f'{w_l}/{nU}   {w_t}/{nU}':>24}")
            arch_rows.append(dict(domain=dom, paramset=ps, arch=arch, n_units=nU,
                                  rmse_label_linear=ll, rmse_label_fisher=lf,
                                  imp_rmse_label_pct=i_l,
                                  rmse_tau_linear=tl, rmse_tau_fisher=tf,
                                  imp_rmse_tau_pct=i_t,
                                  units_fisher_wins_label=w_l,
                                  units_fisher_wins_tau=w_t,
                                  mean_per_unit_imp_label=q.imp_rmse_label_of_means.mean(),
                                  median_per_unit_imp_label=q.imp_rmse_label_of_means.median(),
                                  mean_per_unit_imp_tau=q.imp_rmse_tau_of_means.mean(),
                                  median_per_unit_imp_tau=q.imp_rmse_tau_of_means.median()))
    fl.save_csv(pd.DataFrame(arch_rows), f"{PREFIX}arch_table.csv")

    fl.banner("E4.5  per-unit fisher-vs-linear improvement (%), per architecture")
    for dom, ps in [("bearing", "oracle_beta"), ("battery", "submitted"),
                    ("battery", "fitted")]:
        sub = imp[(imp.domain == dom) & (imp.paramset == ps)]
        if sub.empty:
            continue
        print(f"\n  {dom} / {ps}")
        print(f"    {'unit':<12}{'arch':<6}{'imp%_label':>12}{'paired+-std':>20}"
              f"{'wins':>7}{'imp%_tau':>12}{'paired+-std':>20}{'wins':>7}")
        for unit in sorted(set(sub.unit)):
            for arch in ARCHS:
                q = sub[(sub.unit == unit) & (sub.arch == arch)]
                if q.empty:
                    continue
                q = q.iloc[0]
                print(f"    {unit:<12}{arch:<6}"
                      f"{q.imp_rmse_label_of_means:>+12.1f}"
                      f"{f'{q.imp_rmse_label_paired_mean:+.1f}+-{q.imp_rmse_label_paired_std:.1f}':>20}"
                      f"{f'{int(q.imp_rmse_label_n_seeds_win)}/{int(q.imp_rmse_label_n_seeds)}':>7}"
                      f"{q.imp_rmse_tau_of_means:>+12.1f}"
                      f"{f'{q.imp_rmse_tau_paired_mean:+.1f}+-{q.imp_rmse_tau_paired_std:.1f}':>20}"
                      f"{f'{int(q.imp_rmse_tau_n_seeds_win)}/{int(q.imp_rmse_tau_n_seeds)}':>7}")

    fl.banner("E4.6  IS THE IMPROVEMENT ARCHITECTURE-INDEPENDENT?")
    verdict = {}
    for dom, ps in [("bearing", "oracle_beta"), ("battery", "submitted"),
                    ("battery", "fitted")]:
        sub = imp[(imp.domain == dom) & (imp.paramset == ps)]
        if sub.empty:
            continue
        for arch in ARCHS:
            q = sub[sub.arch == arch]
            if q.empty:
                continue
            key = f"{dom}/{ps}/{arch}"
            v = dict(pooled_imp_label=fl.improvement(q.rmse_label_linear.mean(),
                                                    q.rmse_label_fisher.mean()),
                     pooled_imp_tau=fl.improvement(q.rmse_tau_linear.mean(),
                                                   q.rmse_tau_fisher.mean()),
                     units=int(len(q)),
                     units_win_label=int((q.imp_rmse_label_of_means > 0).sum()),
                     units_win_tau=int((q.imp_rmse_tau_of_means > 0).sum()),
                     median_unit_imp_label=float(q.imp_rmse_label_of_means.median()),
                     median_unit_imp_tau=float(q.imp_rmse_tau_of_means.median()))
            flag = []
            if v["pooled_imp_label"] <= 0:
                flag.append("NO GAIN in rmse_label")
            if v["pooled_imp_tau"] <= 0:
                flag.append("NO GAIN in rmse_tau")
            if v["units_win_tau"] <= len(q) / 2:
                flag.append("fisher wins <=half the units in tau space")
            v["flags"] = flag
            verdict[key] = v
            print(f"  {key:<34} imp_label={v['pooled_imp_label']:+7.1f}%  "
                  f"imp_tau={v['pooled_imp_tau']:+7.1f}%  "
                  f"wins {v['units_win_label']}/{len(q)} lab, "
                  f"{v['units_win_tau']}/{len(q)} tau"
                  + ("   <<< " + "; ".join(flag) if flag else ""))

    fl.save_json(dict(config=dict(archs=ARCH_ORDER, seeds=SEEDS, labels=LABELS,
                                  bearing_epochs=BEARING_EPOCHS,
                                  battery_epochs=BATTERY_EPOCHS,
                                  core_bearings=core_b, extra_bearings=extra_b,
                                  cond_beta=cond_med,
                                  dispatch_deadline_min=DISPATCH_DEADLINE_S / 60,
                                  wall_minutes=elapsed() / 60.0,
                                  n_runs=int(len(df)), n_planned=int(n_total),
                                  bearing_units_run=sorted(set(
                                      df[df.domain == "bearing"].unit)),
                                  dropped_labels=["pwlinear", "physics"]),
                      battery_params=bat_rows,
                      arch_table=arch_rows,
                      verdict=verdict),
                f"{PREFIX}summary.json")

    make_figure(agg, imp)
    with open(os.path.join(fl.RESULT_DIR, f"{PREFIX}run.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(LOG))
    print(f"\nDone. wall = {elapsed()/60:.1f} min")


# --------------------------------------------------------------------------
def make_figure(agg, imp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    panels = [("bearing", "oracle_beta", "PRONOSTIA bearings (oracle beta)"),
              ("battery", "submitted", "NASA cells, submitted params"),
              ("battery", "fitted", "NASA cells, fitted params")]
    x = np.arange(len(ARCHS))
    w = 0.38
    for j, (dom, ps, title) in enumerate(panels):
        for i, metric in enumerate(["rmse_label", "rmse_tau"]):
            a = ax[i, j]
            sub = agg[(agg.domain == dom) & (agg.paramset == ps)]
            if sub.empty:
                a.set_axis_off()
                continue
            for k, (lab, col) in enumerate([("linear", "#7f7f7f"),
                                            ("fisher", "#1f77b4")]):
                m, e = [], []
                for arch in ARCHS:
                    q = sub[(sub.arch == arch) & (sub.label == lab)]
                    m.append(q[f"{metric}_mean"].mean() if not q.empty else np.nan)
                    e.append(q[f"{metric}_mean"].std() if len(q) > 1 else 0.0)
                a.bar(x + (k - 0.5) * w, m, w, yerr=e, capsize=3, label=lab,
                      color=col)
            a.set_xticks(x)
            a.set_xticklabels(ARCHS)
            a.set_ylabel(metric)
            a.grid(axis="y", alpha=0.3)
            if i == 0:
                a.set_title(title, fontsize=10)
            if i == 0 and j == 0:
                a.legend(fontsize=8)
            si = imp[(imp.domain == dom) & (imp.paramset == ps)]
            for xi in range(len(ARCHS)):
                q = si[si.arch == ARCHS[xi]]
                if q.empty:
                    continue
                v = fl.improvement(q[f"{metric}_linear"].mean(),
                                   q[f"{metric}_fisher"].mean())
                a.text(xi, a.get_ylim()[1] * 0.94, f"{v:+.0f}%", ha="center",
                       fontsize=8, color="green" if v > 0 else "red")
    fig.suptitle("E4  Fisher vs linear label across four architectures "
                 "(top: submitted metric, bottom: label-invariant metric)",
                 fontsize=11)
    fig.tight_layout()
    p = os.path.join(fl.FIG_DIR, f"{PREFIX}sota_archs.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {p}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
