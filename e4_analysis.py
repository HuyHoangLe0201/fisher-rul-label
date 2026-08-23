"""
E4 post-hoc analysis — reads results/e4_runs.csv (produced by e4_sota_archs.py)
and produces:

  * the extended architecture-independence table (4 architectures), side by side
    with the numbers PRINTED IN THE SUBMITTED MANUSCRIPT (Table 'tab:arch'),
    clearly separated into COMPUTED-HERE and QUOTED-FROM-PAPER blocks;
  * paired significance tests (Wilcoxon signed-rank + paired t) of fisher vs
    linear, per architecture, in BOTH metric spaces;
  * a reproduction check of the submitted LSTM / CNN improvements.

Nothing here re-trains anything.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats

import fisher_lab as fl

PREFIX = "e4_"
ARCHS = ["lstm", "cnn", "attn", "tcn"]

# ---------------------------------------------------------------------------
# QUOTED from the submitted manuscript, Table "Architecture Independence"
# (Fisher_Optimal_Label_MSSP.tex, label tab:arch).  5 seeds, rmse_label metric.
# These are NOT computed by this script.
# ---------------------------------------------------------------------------
PAPER_TAB_ARCH = {
    "Bearing2_2": dict(cvi=0.58, lstm=+55.9, cnn=+58.6),
    "Bearing2_1": dict(cvi=0.58, lstm=+26.1, cnn=+26.2),
    "Bearing3_2": dict(cvi=2.02, lstm=+77.6, cnn=+74.0),
    "Bearing3_1": dict(cvi=2.02, lstm=+38.7, cnn=+51.4),
    "Bearing1_1": dict(cvi=2.18, lstm=+75.8, cnn=+81.7),
    "Bearing1_2": dict(cvi=2.18, lstm=+68.9, cnn=+79.3),
    "B0006": dict(cvi=4.65, lstm=+66.0, cnn=+81.2),
    "B0005": dict(cvi=5.69, lstm=+58.4, cnn=+79.8),
    "B0007": dict(cvi=6.15, lstm=+49.1, cnn=+81.5),
    "B0018": dict(cvi=7.82, lstm=+71.3, cnn=+69.5),
}
PAPER_MEAN = dict(lstm=+58.8, cnn=+68.3)


def seed_means(df):
    return (df.groupby(["domain", "paramset", "unit", "arch", "label", "seed"])
              [["rmse_label", "rmse_tau"]].mean().reset_index())


def paired_frame(df, metric):
    """One row per (domain,paramset,unit,arch,seed) with linear & fisher side by side."""
    piv = (df.pivot_table(index=["domain", "paramset", "unit", "arch", "seed"],
                          columns="label", values=metric)
             .reset_index())
    if "linear" not in piv or "fisher" not in piv:
        return pd.DataFrame()
    piv = piv.dropna(subset=["linear", "fisher"])
    piv["imp"] = (piv["linear"] - piv["fisher"]) / piv["linear"] * 100.0
    return piv


def main():
    src = os.path.join(fl.RESULT_DIR, f"{PREFIX}runs.csv")
    df = pd.read_csv(src)
    fl.banner(f"E4 analysis — {len(df)} runs from {src}")
    print("labels present:", sorted(set(df.label)))
    print("archs present :", sorted(set(df.arch)))
    print("seeds present :", sorted(set(df.seed)))

    rows = []
    for metric in ("rmse_label", "rmse_tau"):
        pf = paired_frame(df, metric)
        if pf.empty:
            continue
        for (dom, ps, arch), sub in pf.groupby(["domain", "paramset", "arch"]):
            # unit-level (average over seeds first) -> independent units
            u = sub.groupby("unit")[["linear", "fisher"]].mean()
            n = len(u)
            imp_pooled = fl.improvement(u.linear.mean(), u.fisher.mean())
            imp_unit = ((u.linear - u.fisher) / u.linear * 100.0)
            try:
                w_stat, w_p = stats.wilcoxon(u.linear, u.fisher)
            except Exception:
                w_stat, w_p = np.nan, np.nan
            t_stat, t_p = stats.ttest_rel(u.linear, u.fisher)
            # run-level (unit x seed) -- more power, but seeds are not independent units
            try:
                _, wr_p = stats.wilcoxon(sub.linear, sub.fisher)
            except Exception:
                wr_p = np.nan
            rows.append(dict(metric=metric, domain=dom, paramset=ps, arch=arch,
                             n_units=n, n_runs=len(sub),
                             linear=u.linear.mean(), fisher=u.fisher.mean(),
                             imp_pooled_pct=imp_pooled,
                             imp_unit_mean_pct=imp_unit.mean(),
                             imp_unit_std_pct=imp_unit.std(),
                             imp_unit_min_pct=imp_unit.min(),
                             imp_unit_max_pct=imp_unit.max(),
                             units_win=int((imp_unit > 0).sum()),
                             runs_win=int((sub.imp > 0).sum()),
                             wilcoxon_p_units=w_p, ttest_p_units=t_p,
                             wilcoxon_p_runs=wr_p))
    st = pd.DataFrame(rows)
    fl.save_csv(st, f"{PREFIX}stats.csv")

    for metric in ("rmse_label", "rmse_tau"):
        fl.banner(f"E4.A  fisher vs linear, paired tests — metric = {metric}", "-")
        s = st[st.metric == metric]
        print(f"  {'domain/paramset':<24}{'arch':<6}{'linear':>9}{'fisher':>9}"
              f"{'imp%':>8}{'unit imp% mean+-std':>22}{'range':>18}"
              f"{'win':>7}{'W p(u)':>9}{'t p(u)':>9}{'W p(run)':>10}")
        for _, r in s.iterrows():
            print(f"  {r.domain+'/'+r.paramset:<24}{r.arch:<6}"
                  f"{r.linear:>9.4f}{r.fisher:>9.4f}{r.imp_pooled_pct:>+8.1f}"
                  f"{f'{r.imp_unit_mean_pct:+.1f}+-{r.imp_unit_std_pct:.1f}':>22}"
                  f"{f'[{r.imp_unit_min_pct:+.0f},{r.imp_unit_max_pct:+.0f}]':>18}"
                  f"{f'{r.units_win}/{r.n_units}':>7}"
                  f"{r.wilcoxon_p_units:>9.4f}{r.ttest_p_units:>9.4f}"
                  f"{r.wilcoxon_p_runs:>10.5f}")
        if metric == "rmse_tau":
            print("  NOTE n=6 units -> smallest attainable Wilcoxon p is 0.031;")
            print("       n=4 units -> smallest attainable Wilcoxon p is 0.125, so the "
                  "battery unit-level test can never reach 0.05.")

    # ------------------------------------------------------------------
    # extended architecture-independence table
    # ------------------------------------------------------------------
    fl.banner("E4.B  EXTENDED ARCHITECTURE-INDEPENDENCE TABLE")
    print("  per-unit fisher-vs-linear improvement (%).")
    print("  [C] = computed by this experiment (3 seeds).  "
          "[P] = quoted from the submitted manuscript Table 'tab:arch' (5 seeds).")
    pf_l = paired_frame(df, "rmse_label")
    pf_t = paired_frame(df, "rmse_tau")

    def unit_imp(pf, unit, arch, ps):
        q = pf[(pf.unit == unit) & (pf.arch == arch) & (pf.paramset == ps)]
        if q.empty:
            return np.nan
        u = q[["linear", "fisher"]].mean()
        return fl.improvement(u.linear, u.fisher)

    order = ["Bearing1_1", "Bearing1_2", "Bearing2_1", "Bearing2_2",
             "Bearing3_1", "Bearing3_2", "B0005", "B0006", "B0007", "B0018"]
    tab_rows = []
    for ps_label, ps in [("submitted-params", "submitted"), ("fitted-params", "fitted")]:
        print(f"\n  --- batteries: {ps_label} "
              f"(bearings are unaffected, shown once under submitted-params) ---"
              if ps == "fitted" else
              f"\n  --- bearings (oracle beta) + batteries: {ps_label} ---")
        print(f"    {'unit':<12}"
              + "".join(f"{'[C] ' + a + ' lab':>17}" for a in ARCHS)
              + f"{'[P] lstm lab':>15}{'[P] cnn lab':>14}")
        print(f"    {'':<12}"
              + "".join(f"{'[C] ' + a + ' tau':>17}" for a in ARCHS))
        for unit in order:
            dom = "bearing" if unit.startswith("Bearing") else "battery"
            use_ps = "oracle_beta" if dom == "bearing" else ps
            if dom == "bearing" and ps == "fitted":
                continue
            vals_l = [unit_imp(pf_l, unit, a, use_ps) for a in ARCHS]
            vals_t = [unit_imp(pf_t, unit, a, use_ps) for a in ARCHS]
            if all(np.isnan(v) for v in vals_l):
                continue
            pap = PAPER_TAB_ARCH.get(unit, {})
            print(f"    {unit:<12}"
                  + "".join(f"{v:>+17.1f}" if np.isfinite(v) else f"{'--':>17}"
                            for v in vals_l)
                  + f"{pap.get('lstm', float('nan')):>+15.1f}"
                    f"{pap.get('cnn', float('nan')):>+14.1f}")
            print(f"    {'':<12}"
                  + "".join(f"{v:>+17.1f}" if np.isfinite(v) else f"{'--':>17}"
                            for v in vals_t))
            rec = dict(unit=unit, domain=dom, paramset=use_ps)
            for a, vl, vt in zip(ARCHS, vals_l, vals_t):
                rec[f"imp_label_{a}_computed"] = vl
                rec[f"imp_tau_{a}_computed"] = vt
            rec["imp_label_lstm_paper"] = pap.get("lstm", np.nan)
            rec["imp_label_cnn_paper"] = pap.get("cnn", np.nan)
            tab_rows.append(rec)
    tab = pd.DataFrame(tab_rows)
    fl.save_csv(tab, f"{PREFIX}extended_arch_table.csv")

    # ------------------------------------------------------------------
    # reproduction check of the paper's LSTM / CNN column
    # ------------------------------------------------------------------
    fl.banner("E4.C  do our recomputed LSTM / CNN match the submitted table?")
    print("  (submitted numbers used 5 seeds and, for batteries, the hard-coded "
          "parameters)")
    for a in ("lstm", "cnn"):
        cm, pv = [], []
        for unit, pap in PAPER_TAB_ARCH.items():
            dom = "bearing" if unit.startswith("Bearing") else "battery"
            ps = "oracle_beta" if dom == "bearing" else "submitted"
            v = unit_imp(pf_l, unit, a, ps)
            if np.isfinite(v):
                cm.append(v)
                pv.append(pap[a])
        if not cm:
            continue
        cm, pv = np.array(cm), np.array(pv)
        print(f"    {a:<5} computed mean {cm.mean():+6.1f}%  "
              f"paper mean {pv.mean():+6.1f}% (paper's own stated mean "
              f"{PAPER_MEAN[a]:+.1f}%)   "
              f"mean |diff| = {np.abs(cm-pv).mean():5.1f} pts  "
              f"max |diff| = {np.abs(cm-pv).max():5.1f} pts  "
              f"corr = {np.corrcoef(cm, pv)[0,1]:+.2f}  n={len(cm)}")

    # ------------------------------------------------------------------
    # architecture-level verdict
    # ------------------------------------------------------------------
    fl.banner("E4.D  VERDICT — architecture independence, per metric")
    for metric in ("rmse_label", "rmse_tau"):
        print(f"\n  metric = {metric}")
        for dom, ps in [("bearing", "oracle_beta"), ("battery", "submitted"),
                        ("battery", "fitted")]:
            s = st[(st.metric == metric) & (st.domain == dom) & (st.paramset == ps)]
            if s.empty:
                continue
            pos = s[s.imp_pooled_pct > 0].arch.tolist()
            neg = s[s.imp_pooled_pct <= 0].arch.tolist()
            print(f"    {dom}/{ps}: gain in {len(pos)}/{len(s)} archs "
                  f"-> positive {pos}  negative {neg}")
            print("       pooled imp% by arch: "
                  + "  ".join(f"{r.arch}={r.imp_pooled_pct:+.1f}"
                              for _, r in s.iterrows()))
    print("\nDone.")


if __name__ == "__main__":
    main()
