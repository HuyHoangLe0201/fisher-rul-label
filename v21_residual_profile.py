"""
V21 -- the missing measurement: the model's label-space residual as a function of tau.

Every attempt so far to bridge label-space error and tau-space error has used aggregate
RMSEs, and all of them failed. The reason is that rmse_tau^2 = int sigma_eps^2/g'^2 is
dominated by the region where |g'| is smallest, while rmse_label is an average over the
whole trajectory. A scalar cannot identify a tau-varying integrand.

This saves the per-sample residuals so the integrand can be inspected directly:
  * is |tau_hat - tau| ~ |label residual| / |g'(tau)| pointwise?  (the delta method)
  * how does the label residual itself scale with |g'(tau)| locally?  (the exponent alpha)
"""
import os
import numpy as np
import pandas as pd
import fisher_lab as fl
import protocol_v2 as pv

GAMMAS = [0.0, 0.5, 1.0]
BETA_CLAMP = (2.0, 5.0)
WIN, EPOCHS, SEED = fl.BEARING_WIN, 40, 42
OUT = os.path.join(fl.RESULT_DIR, "v21_residuals.csv")
fl.banner("V21 per-tau residual profile")

def nls_beta(hi):
    t = np.linspace(0, 1, len(hi))
    g = np.geomspace(*BETA_CLAMP, 240)
    return float(g[int(np.argmin([np.sum((fl.y_power(t, b) - hi) ** 2) for b in g]))])

tr_b = fl.load_bearing_set(fl.PRONOSTIA_FULL)
te_b = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
tr, te = sorted(tr_b), sorted(te_b)
ratio = pv.calibrate_failure_ratio([tr_b[u]["rms"] for u in tr])
tr_hi = {u: pv.deployable_hi(tr_b[u]["rms"], ratio) for u in tr}
te_hi = {u: pv.deployable_hi(te_b[u]["rms"], ratio) for u in te}
bt = {u: nls_beta(tr_hi[u]) for u in tr}
prior = float(np.median(list(bt.values())))
print(f"  fleet beta prior = {prior:.2f}", flush=True)

rows = []
for gam in GAMMAS:
    def lab(b, _g=gam):
        ys = fl.y_power(fl.TAU_FINE, b)
        return (1 - _g) * (1 - fl.TAU_FINE) + _g * ys
    Xs, ys_ = [], []
    for u in tr:
        g = lab(bt[u])
        d = pv.build_dataset_v2(tr_hi[u], {"b": lambda t, _g=g: np.interp(t, fl.TAU_FINE, _g)},
                                WIN, include_tau=False, split=None, extra="bearing")
        Xs.append(d["X"]); ys_.append(d["b"])
    net = fl.train_net(np.concatenate(Xs), np.concatenate(ys_), arch="lstm",
                       seed=SEED, epochs=EPOCHS, threads=6)
    grid = lab(prior)
    gp = np.abs(np.gradient(grid, fl.TAU_FINE))
    for u in te:
        d = pv.build_dataset_v2(te_hi[u], {"b": lambda t, _g=grid: np.interp(t, fl.TAU_FINE, _g)},
                                WIN, include_tau=False, split=None, extra="bearing")
        p = fl.predict(net, d["X"])
        th = fl.invert_label(p, grid, fl.TAU_FINE)
        for k in range(len(p)):
            t = d["tau"][k]
            rows.append(dict(gamma=gam, unit=u, tau=t,
                             res_label=abs(p[k] - d["b"][k]),
                             res_tau=abs(th[k] - t),
                             gprime=float(np.interp(t, fl.TAU_FINE, gp))))
    print(f"  gamma={gam} done, {len(rows)} rows", flush=True)

df = pd.DataFrame(rows)
fl.save_csv(df, "v21_residuals.csv")
fl.banner("V21: pointwise delta-method check, binned in tau")
for gam in GAMMAS:
    s = df[df.gamma == gam].copy()
    s["bin"] = pd.cut(s.tau, np.linspace(0, 1, 11))
    g = s.groupby("bin", observed=True).agg(tau=("tau", "mean"), rl=("res_label", "mean"),
                                            rt=("res_tau", "mean"), gp=("gprime", "mean"))
    g["predicted_rt"] = g.rl / np.maximum(g.gp, 1e-6)
    print(f"\n[gamma={gam}]")
    print(f"  {'tau':>6}{'|g|':>9}{'res_label':>11}{'res_tau':>10}{'pred res_tau':>14}{'ratio':>8}")
    for _, r in g.iterrows():
        print(f"  {r.tau:>6.2f}{r.gp:>9.3f}{r.rl:>11.4f}{r.rt:>10.4f}"
              f"{r.predicted_rt:>14.4f}{r.rt/max(r.predicted_rt,1e-9):>8.2f}")
