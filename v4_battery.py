"""
V4 — battery rebuild: EoL-anchored records, leave-one-cell-out.

D3 fix: pv.eol_anchored_soh truncates each record at the EoL crossing, so tau=1
is real end of life and the evaluation window is not a constant floor.
D1 fix: include_tau=False, and the held-out unit is a whole cell.

KEY TEST stated in advance, so it cannot be read either way after the fact:
the refitted CVI on the anchored records is 0.606/0.198/0.673/0.054, i.e.
Regime 1-2, where the paper's own Theorem 2 predicts LITTLE OR NO benefit from
label redesign, and two cells fit alpha_b at the lower bound with b~1
(essentially linear degradation, where Corollary 2 says linear is optimal).
So the prediction under test is: fisher ~ linear on the anchored batteries.
A null result here CONFIRMS the diagnostic. A large gain REFUTES it.
"""
import os
import time

import numpy as np
import pandas as pd

import fisher_lab as fl
import protocol_v2 as pv

ARCHS = ["lstm", "cnn"]
LABELS = ["linear", "fisher", "physics"]
SEEDS = [42, 7, 13]
EPOCHS = 80
EOL = 0.80
WIN = fl.BATTERY_WIN
OUT = os.path.join(fl.RESULT_DIR, "v4_runs.csv")

fl.banner("V4.1  anchored records, refits, and the D3 check")

cells, meta_rows = {}, []
for c in fl.BATTERY_CELLS:
    soh, caps, meta = pv.eol_anchored_soh(c, eol_frac=EOL, return_raw=True)
    fit = fl.fit_battery_params(soh)
    cvi = fl.compute_CVI(fl.y_battery, fl.TAU, ab=fit["ab"], b=fit["b"])
    sat_old = pv.saturation_report(fl.load_battery_capacity(c, eol_frac=EOL)[0],
                                   win=WIN)
    sat_new = pv.saturation_report(soh, win=WIN)
    cells[c] = dict(soh=soh, fit=fit, cvi=cvi, n=len(soh), meta=meta)
    meta_rows.append(dict(cell=c, n_full=meta["n_full"], n_used=meta["n_used"],
                          frac_of_record=meta["frac_of_record"],
                          ab=fit["ab"], b=fit["b"], r2=fit["r2"], CVI=cvi,
                          frac_zero_submitted=sat_old["frac_zero"],
                          frac_zero_anchored=sat_new["frac_zero"],
                          test_std_submitted=sat_old["test_std"],
                          test_std_anchored=sat_new["test_std"]))
    print(f"  {c}: n {meta['n_full']}->{meta['n_used']} "
          f"({meta['frac_of_record']*100:.0f}%)  ab={fit['ab']:.3f} b={fit['b']:.3f} "
          f"R2={fit['r2']:.4f}  CVI={cvi:.3f}  "
          f"frac_zero {sat_old['frac_zero']*100:.0f}%->{sat_new['frac_zero']*100:.1f}%",
          flush=True)
fl.save_csv(pd.DataFrame(meta_rows), "v4_anchored_meta.csv")

# fleet-prior parameters: fitted on the OTHER three cells
def fleet_params(exclude):
    ab = float(np.median([cells[c]["fit"]["ab"] for c in cells if c != exclude]))
    b = float(np.median([cells[c]["fit"]["b"] for c in cells if c != exclude]))
    return ab, b

fl.banner("V4.2  leave-one-cell-out")
print(f"archs={ARCHS} labels={LABELS} seeds={SEEDS} epochs={EPOCHS}\n", flush=True)

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev.test_cell, prev.param_src, prev.arch, prev.label, prev.seed))
    print(f"resuming: {len(done)} runs on disk\n", flush=True)

t0 = time.time()
for test_cell, train_cells in pv.lobo_folds(list(cells)):
    for param_src in ("percell", "fleet"):
        if param_src == "percell":
            pars = {c: (cells[c]["fit"]["ab"], cells[c]["fit"]["b"]) for c in cells}
        else:
            ab, b = fleet_params(test_cell)
            pars = {c: (ab, b) for c in cells}

        unit_ds, unit_grids = {}, {}
        for c in cells:
            ab, b = pars[c]
            fns, grids = fl.standard_label_fns("battery", ab=ab, b=b)
            unit_ds[c] = pv.build_dataset_v2(cells[c]["soh"], fns, WIN,
                                            include_tau=False, split=None,
                                            extra="battery")
            unit_grids[c] = grids

        dte = unit_ds[test_cell]
        ns = pv.no_skill(dte["tau"])
        ab_t, b_t = pars[test_cell]
        cvi_t = fl.compute_CVI(fl.y_battery, fl.TAU, ab=ab_t, b=b_t)
        print(f"--- test={test_cell} params={param_src} (ab={ab_t:.3f} b={b_t:.3f} "
              f"CVI={cvi_t:.3f}) n_test={dte['n']} noskill={ns['constant_mid']:.4f}",
              flush=True)

        for arch in ARCHS:
            for label in LABELS:
                Xtr, ytr = pv.assemble_cross_unit(unit_ds, train_cells, label)
                for seed in SEEDS:
                    key = (test_cell, param_src, arch, label, seed)
                    if key in done:
                        continue
                    ts = time.time()
                    # threads=2: V2 is running concurrently on the same machine
                    net = fl.train_net(Xtr, ytr, arch=arch, seed=seed,
                                       epochs=EPOCHS, threads=2)
                    m, _, _ = pv.evaluate_v2(net, dte["X"], dte["tau"],
                                             dte["y_obs"], label,
                                             unit_grids[test_cell],
                                             total_cycles=cells[test_cell]["n"])
                    row = dict(test_cell=test_cell, param_src=param_src,
                               ab=ab_t, b=b_t, CVI=cvi_t, arch=arch,
                               label=label, seed=seed, n_train=len(Xtr),
                               n_test=dte["n"],
                               secs=round(time.time() - ts, 1), **m)
                    pd.DataFrame([row]).to_csv(
                        OUT, mode="a", header=not os.path.exists(OUT), index=False)
                    print(f"    {arch:<5} {label:<8} s{seed:<5} "
                          f"rmse_label={m['rmse_label']:.4f} "
                          f"rmse_tau={m['rmse_tau']:.4f} "
                          f"skill={m['skill_score']:+.3f} "
                          f"{'BEATS' if m['beats_noskill'] else '     '} "
                          f"({row['secs']}s)", flush=True)

print(f"\ntotal {time.time()-t0:.0f}s -> {OUT}", flush=True)

# ---------------------------------------------------------------- summary ---
d = pd.read_csv(OUT)
fl.banner("V4 summary — is fisher ~ linear, as the anchored CVI predicts?")
for param_src in sorted(d.param_src.unique()):
    s = d[d.param_src == param_src]
    print(f"\n[params={param_src}]")
    print(f"  {'cell':<8}{'CVI':>7}{'lin_lab':>9}{'fis_lab':>9}{'imp_lab':>9}"
          f"{'lin_tau':>9}{'fis_tau':>9}{'imp_tau':>9}{'noskill':>9}")
    it = []
    for c in sorted(s.test_cell.unique()):
        g = s[s.test_cell == c].groupby("label")[
            ["rmse_label", "rmse_tau"]].mean()
        if "linear" not in g.index or "fisher" not in g.index:
            continue
        cvi = s[s.test_cell == c]["CVI"].iloc[0]
        nsv = s[s.test_cell == c]["noskill_constant_mid"].iloc[0]
        a_ = fl.improvement(g.loc["linear", "rmse_label"], g.loc["fisher", "rmse_label"])
        b_ = fl.improvement(g.loc["linear", "rmse_tau"], g.loc["fisher", "rmse_tau"])
        it.append(b_)
        print(f"  {c:<8}{cvi:7.3f}{g.loc['linear','rmse_label']:9.4f}"
              f"{g.loc['fisher','rmse_label']:9.4f}{a_:+9.1f}"
              f"{g.loc['linear','rmse_tau']:9.4f}{g.loc['fisher','rmse_tau']:9.4f}"
              f"{b_:+9.1f}{nsv:9.4f}")
    if it:
        print(f"  mean imp_tau = {np.mean(it):+.1f}%  "
              f"(Theorem 2 predicts ~0 for CVI<1)")
    nb = s.groupby("label")["beats_noskill"].mean()
    print("  frac beating no-skill:",
          ", ".join(f"{k}={v*100:.0f}%" for k, v in nb.items()))
