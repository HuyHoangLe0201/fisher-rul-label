"""
protocol_v2.py — the corrected evaluation protocol for the MSSP revision.

The submitted protocol has three defects, all verified in results/SYNTHESIS.md:

  D1  normalised time tau is fed to the network as an input channel while the
      train/test split is temporal (train tau<=0.7, test tau>0.7), so every
      reported number is extrapolation of a monotone function outside its
      training range. A no-skill constant scores width/sqrt(12) and almost
      nothing beats it.
  D2  the bearing health indicator is normalised by the FINAL envelope value of
      the same record, i.e. it needs the failure time it is supposed to predict.
  D3  the battery state of health is clipped at C_eol = 0.8*C_nom, which all
      four NASA cells cross long before the end of the record, so the entire
      test window is identically zero and RMSE degenerates to RMS(prediction).

This module supplies leak-free replacements:

  * deployable_hi()        — HI from a failure threshold calibrated on OTHER
                             units, scaled by the test unit's own early life
  * eol_anchored_soh()     — battery record truncated at the EoL crossing, so
                             tau = 1 at end of life and no clipped plateau
  * build_dataset_v2()     — windowing with include_tau switchable
  * assemble_cross_unit()  — train on a set of units, test on held-out units
  * no_skill()             — constant-tau, persistence and train-mean references
  * evaluate_v2()          — rmse_label, rmse_tau, rmse_rul_cycles + no-skill

Everything else (labels, Fisher construction, models, training) is reused from
fisher_lab.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

import fisher_lab as fl


# ============================================================================
# 1. bearing health indicator without failure-time leakage  (fixes D2)
# ============================================================================
def rms_envelope(rms, win=None):
    rms = np.asarray(rms, float)
    n = len(rms)
    if win is None:
        win = max(min(21, n // 4 * 2 + 1), 5)
    s = savgol_filter(rms, win, 3) if n > win else rms
    return np.maximum.accumulate(s)


def early_baseline(rms, frac=0.05, win=None):
    """Reference healthy level, from the first `frac` of the record only."""
    env = rms_envelope(rms, win)
    k = max(int(round(frac * len(env))), 3)
    return float(np.median(env[:k]))


def calibrate_failure_ratio(train_rms_list, frac=0.05):
    """Failure threshold as a MULTIPLE of the early-life envelope level.

    Calibrated on training units only. Scale-free, so it transfers across
    bearings whose absolute vibration levels differ by operating condition.
    """
    ratios = []
    for rms in train_rms_list:
        base = early_baseline(rms, frac)
        env = rms_envelope(rms)
        if base > 1e-9:
            ratios.append(float(env[-1] / base))
    if not ratios:
        return 2.0
    return float(np.median(ratios))


def deployable_hi(rms, fail_ratio, frac=0.05, win=None):
    """HI in [0,1] using only (a) this unit's early life and (b) a threshold
    calibrated on other units. Never touches this unit's failure time."""
    env = rms_envelope(rms, win)
    base = early_baseline(rms, frac, win)
    fail = base * fail_ratio
    hi = 1.0 - (env - base) / max(fail - base, 1e-9)
    return np.clip(hi, 0.0, 1.0)


def hi_leakage_report(rms, fail_ratio, frac=0.05):
    """How much the leak-free HI differs from the submitted monotone_hi."""
    a = fl.monotone_hi(rms)
    b = deployable_hi(rms, fail_ratio, frac)
    return dict(rmse=fl.rmse(a, b), max_abs=float(np.abs(a - b).max()),
                end_value_leakfree=float(b[-1]), end_value_submitted=float(a[-1]),
                frac_saturated_leakfree=float((b <= 0).mean()))


# ============================================================================
# 2. battery state of health without a clipped plateau  (fixes D3)
# ============================================================================
def eol_anchored_soh(cell, root=fl.NASA_BATTERY, eol_frac=0.80,
                     smooth=5, return_raw=False):
    """Truncate the record at the first EoL crossing and rescale to [0,1].

    tau = 1 then corresponds to actual end of life, so the evaluation window
    carries real variation instead of a constant floor.
    """
    _, caps = fl.load_battery_capacity(cell, root=root, eol_frac=eol_frac)
    caps = np.asarray(caps, float)
    c_nom = float(caps[0])
    c_eol = eol_frac * c_nom

    # smooth before threshold crossing so a single noisy dip does not truncate
    if smooth and len(caps) > smooth:
        k = smooth if smooth % 2 == 1 else smooth + 1
        cs = savgol_filter(caps, min(k, len(caps) // 2 * 2 - 1), 1)
    else:
        cs = caps
    below = np.where(cs <= c_eol)[0]
    end = int(below[0]) if len(below) else len(caps) - 1
    end = max(end, 20)                       # keep enough cycles to window

    cut = caps[:end + 1]
    soh = (cut - c_eol) / (c_nom - c_eol + 1e-12)
    soh = np.clip(soh, 0.0, 1.0)
    if return_raw:
        return soh, cut, dict(n_full=len(caps), n_used=len(cut), c_nom=c_nom,
                              c_eol=c_eol, eol_index=end,
                              frac_of_record=len(cut) / len(caps))
    return soh


def saturation_report(signal, split=0.7, win=30):
    """Fraction of the test window pinned at the floor — the D3 diagnostic."""
    sig = np.asarray(signal, float)
    n = len(sig)
    idx = np.arange(win, n)
    sp = int(split * len(idx))
    te = sig[idx[sp:]]
    return dict(n_test=len(te), test_min=float(te.min()), test_max=float(te.max()),
                test_std=float(te.std()), frac_zero=float((te <= 0).mean()))


# ============================================================================
# 3. windowing with a tau switch  (fixes D1)
# ============================================================================
def build_dataset_v2(signal, label_fns, win, include_tau=False, split=None,
                     extra="bearing", tau=None):
    """Windowed dataset. split=None keeps the whole record (for cross-unit use).

    include_tau=False drops the normalised-time channel, so the network must
    infer health state from the signal instead of reading the answer.
    """
    sig = np.asarray(signal, float)
    n = len(sig)
    if tau is None:
        tau = np.linspace(0.0, 1.0, n)
    tau = np.asarray(tau, float)

    X, tc, obs = [], [], []
    for i in range(win, n):
        w = sig[i - win:i]
        dc = np.diff(w, prepend=w[0])
        chans = [w, dc]
        if extra == "battery":
            cum = np.cumsum(np.abs(dc))
            cum = (cum - cum.min()) / (cum.max() - cum.min() + 1e-8)
            chans.append(cum)
        if include_tau:
            chans.append(np.linspace(tau[i - win], tau[i], win))
        X.append(np.column_stack(chans).astype(np.float32))
        tc.append(tau[i])
        obs.append(sig[i])

    X = np.stack(X)
    tc = np.asarray(tc, float)
    obs = np.asarray(obs, np.float32)

    ds = dict(X=X, tau=tc, y_obs=obs, n_feat=X.shape[2], n=len(X))
    for nm, fn in label_fns.items():
        ds[nm] = np.asarray(fn(tc), np.float32)

    if split is None:
        return ds
    sp = int(split * len(X))
    out = dict(Xtr=X[:sp], Xte=X[sp:], tau_tr=tc[:sp], tau_te=tc[sp:],
               y_obs_tr=obs[:sp], y_obs_te=obs[sp:],
               n_feat=X.shape[2], split_index=sp, n_total=len(X))
    for nm in label_fns:
        out[f"{nm}_tr"] = ds[nm][:sp]
        out[f"{nm}_te"] = ds[nm][sp:]
    return out


# ============================================================================
# 4. cross-unit assembly
# ============================================================================
def assemble_cross_unit(unit_ds, train_units, label_name):
    """Concatenate per-unit datasets into one training set.

    unit_ds : {unit_name: dataset from build_dataset_v2(split=None)}
    returns (Xtr, ytr) pooled over train_units.
    """
    Xs, ys = [], []
    for u in train_units:
        d = unit_ds[u]
        Xs.append(d["X"])
        ys.append(d[label_name])
    return np.concatenate(Xs), np.concatenate(ys)


def lobo_folds(units):
    """Leave-one-unit-out folds: [(test_unit, [train_units...]), ...]"""
    units = list(units)
    return [(u, [v for v in units if v != u]) for u in units]


# ============================================================================
# 5. no-skill references
# ============================================================================
def no_skill(tau_te, tau_tr=None):
    """Reference errors in tau space that require no learning.

    constant_mid   : predict the midpoint of the evaluation range
    constant_best  : predict the mean of the evaluation range (oracle constant)
    train_mean     : predict the mean tau of the training range
    """
    t = np.asarray(tau_te, float)
    mid = 0.5 * (t.min() + t.max())
    out = dict(
        constant_mid=fl.rmse(np.full_like(t, mid), t),
        constant_best=fl.rmse(np.full_like(t, t.mean()), t),
        width=float(t.max() - t.min()),
        width_over_sqrt12=float((t.max() - t.min()) / np.sqrt(12.0)),
    )
    if tau_tr is not None and len(tau_tr):
        out["train_mean"] = fl.rmse(np.full_like(t, np.mean(tau_tr)), t)
    return out


# ============================================================================
# 6. evaluation
# ============================================================================
def evaluate_v2(net, X, tau_true, y_obs, label_name, grids,
                tau_grid=fl.TAU_FINE, total_cycles=None, tau_tr=None):
    """All three metrics plus the no-skill references.

    rmse_label       against the measured signal (the submitted metric)
    rmse_tau         label-invariant, after inverting through the own label
    rmse_rul_cycles  practitioner-facing, if total_cycles is given
    """
    p = fl.predict(net, X)
    tau_hat = fl.invert_label(p, grids[label_name], tau_grid)
    tau_true = np.asarray(tau_true, float)

    out = dict(
        rmse_label=fl.rmse(p, y_obs),
        rmse_tau=fl.rmse(tau_hat, tau_true),
        mae_tau=fl.mae(tau_hat, tau_true),
        bias_tau=float(np.mean(tau_hat - tau_true)),
    )
    if total_cycles:
        out["rmse_rul_cycles"] = fl.rmse((1.0 - tau_hat) * total_cycles,
                                         (1.0 - tau_true) * total_cycles)
    out.update({f"noskill_{k}": v for k, v in no_skill(tau_true, tau_tr).items()})
    out["beats_noskill"] = bool(out["rmse_tau"] < out["noskill_constant_mid"])
    out["skill_score"] = float(1.0 - out["rmse_tau"] / (out["noskill_constant_mid"] + 1e-12))
    return out, p, tau_hat


# ============================================================================
# self-test
# ============================================================================
if __name__ == "__main__":
    fl.banner("protocol_v2 self-test")

    print("[1] bearing HI without failure-time leakage")
    bl = fl.load_bearing_set(fl.PRONOSTIA_LEARN)
    names = sorted(bl)
    ratio = calibrate_failure_ratio([bl[n]["rms"] for n in names])
    print(f"    failure ratio calibrated on all 6 Learning_set bearings = {ratio:.3f}")
    for n in names:
        r = hi_leakage_report(bl[n]["rms"], ratio)
        print(f"    {n:<12} rmse(leakfree, submitted)={r['rmse']:.4f}  "
              f"end: leakfree={r['end_value_leakfree']:.3f} submitted={r['end_value_submitted']:.3f}  "
              f"sat={r['frac_saturated_leakfree']*100:.1f}%")

    print("\n[2] battery SoH, EoL-anchored vs submitted")
    for c in fl.BATTERY_CELLS:
        sub, _ = fl.load_battery_capacity(c)
        soh, cut, meta = eol_anchored_soh(c, return_raw=True)
        s_old = saturation_report(sub, win=fl.BATTERY_WIN)
        s_new = saturation_report(soh, win=fl.BATTERY_WIN)
        fit = fl.fit_battery_params(soh)
        print(f"    {c}: n {meta['n_full']}->{meta['n_used']} "
              f"({meta['frac_of_record']*100:.0f}% of record)")
        print(f"       test-window frac_zero: submitted {s_old['frac_zero']*100:5.1f}%  "
              f"-> anchored {s_new['frac_zero']*100:5.1f}%   "
              f"test_std {s_old['test_std']:.4f} -> {s_new['test_std']:.4f}")
        print(f"       refit on anchored record: ab={fit['ab']:.3f} b={fit['b']:.3f} "
              f"R2={fit['r2']:.4f}  CVI={fl.compute_CVI(fl.y_battery, fl.TAU, ab=fit['ab'], b=fit['b']):.3f}")

    print("\n[3] feature channels with and without tau")
    fns, grids = fl.standard_label_fns("power", beta=3.0)
    hi = deployable_hi(bl[names[0]]["rms"], ratio)
    d0 = build_dataset_v2(hi, fns, fl.BEARING_WIN, include_tau=False)
    d1 = build_dataset_v2(hi, fns, fl.BEARING_WIN, include_tau=True)
    print(f"    include_tau=False -> n_feat={d0['n_feat']}   "
          f"include_tau=True -> n_feat={d1['n_feat']}")

    print("\n[4] no-skill references on a 70/30 temporal split")
    ns = no_skill(np.linspace(0.7, 1.0, 300))
    for k, v in ns.items():
        print(f"    {k:<22} {v:.4f}")

    print("\n[5] LOBO folds")
    for te, tr in lobo_folds(names)[:2]:
        print(f"    test={te}  train={tr}")
    print("\nOK.")
