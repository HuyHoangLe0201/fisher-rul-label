"""Leak-free evaluation protocol, diagnostics, and paired unit bootstrap.

Implements Sections 7.1 and 7.5 of Le & Nguyen (2026), resolving the three
conventional single-unit benchmark defects:
  - D1: normalized-time leakage into model inputs
  - D2: failure-time leakage in bearing health-indicator normalization
  - D3: post-EoL saturation plateau in battery SoH evaluation windows
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import savgol_filter

from .fisher import invert_label

FloatArray = NDArray[np.float64]


def _rmse(a: FloatArray, b: FloatArray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: FloatArray, b: FloatArray) -> float:
    return float(np.mean(np.abs(a - b)))


# ---------------------------------------------------------------------------
# Defect D2 fix: deployable bearing health indicator without failure-time leakage
# ---------------------------------------------------------------------------
def rms_envelope(rms: ArrayLike, win: int | None = None) -> FloatArray:
    """Savitzky-Golay smoothed cumulative-maximum RMS envelope."""
    arr = np.asarray(rms, dtype=np.float64)
    n = len(arr)
    if win is None:
        win = max(min(21, n // 4 * 2 + 1), 5)
    if win % 2 == 0:
        win += 1
    smoothed = savgol_filter(arr, win, 3) if n > win else arr
    return np.asarray(np.maximum.accumulate(smoothed), dtype=np.float64)


def early_baseline(rms: ArrayLike, early_frac: float = 0.05, win: int | None = None) -> float:
    """Healthy baseline RMS level estimated from the initial ``early_frac`` of a record."""
    env = rms_envelope(rms, win=win)
    k = max(int(round(float(early_frac) * len(env))), 3)
    return float(np.median(env[:k]))


def calibrate_failure_ratio(
    train_rms_list: Sequence[ArrayLike],
    early_frac: float = 0.05,
) -> float:
    """Calibrate scale-free failure threshold multiple on training units only."""
    ratios = []
    for rms in train_rms_list:
        base = early_baseline(rms, early_frac=early_frac)
        env = rms_envelope(rms)
        if base > 1e-9:
            ratios.append(float(env[-1] / base))
    return float(np.median(ratios)) if ratios else 2.0


def deployable_health_indicator(
    rms: ArrayLike,
    fail_ratio: float,
    early_frac: float = 0.05,
    win: int | None = None,
) -> FloatArray:
    """Compute leak-free health indicator in ``[0, 1]`` using an external ``fail_ratio``."""
    env = rms_envelope(rms, win=win)
    base = early_baseline(rms, early_frac=early_frac, win=win)
    fail = base * float(fail_ratio)
    hi = 1.0 - (env - base) / max(fail - base, 1e-9)
    return np.clip(hi, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Defect D3 fix: EoL-anchored battery SoH & saturation diagnostic
# ---------------------------------------------------------------------------
def eol_anchored_soh(
    capacities: ArrayLike,
    eol_frac: float = 0.80,
    smooth: int = 5,
    return_meta: bool = False,
) -> FloatArray | tuple[FloatArray, dict[str, Any]]:
    """Truncate discharge capacity at first EoL crossing and rescale to ``[0, 1]``."""
    caps = np.asarray(capacities, dtype=np.float64)
    if caps.ndim != 1 or len(caps) < 2:
        raise ValueError("capacities must be a 1-D array with at least 2 cycles.")
    c_nom = float(caps[0])
    c_eol = float(eol_frac) * c_nom

    if smooth and len(caps) > smooth:
        k = int(smooth) if int(smooth) % 2 == 1 else int(smooth) + 1
        k = min(k, len(caps) // 2 * 2 - 1)
        cs = savgol_filter(caps, k, 1) if k >= 3 else caps
    else:
        cs = caps

    below = np.where(cs <= c_eol)[0]
    end = int(below[0]) if len(below) else len(caps) - 1
    end = max(end, min(20, len(caps) - 1))

    cut = caps[: end + 1]
    soh = np.clip((cut - c_eol) / (c_nom - c_eol + 1e-12), 0.0, 1.0)
    if return_meta:
        meta = {
            "n_full": int(len(caps)),
            "n_used": int(len(cut)),
            "c_nom": c_nom,
            "c_eol": c_eol,
            "eol_index": end,
            "frac_of_record": float(len(cut) / len(caps)),
        }
        return soh, meta
    return soh


def saturation_diagnostic(
    signal: ArrayLike,
    split: float = 0.7,
    win: int = 30,
) -> dict[str, float | int]:
    """Measure the fraction of the evaluation window pinned at zero (Defect D3 check)."""
    sig = np.asarray(signal, dtype=np.float64)
    idx = np.arange(int(win), len(sig))
    if len(idx) == 0:
        raise ValueError("signal length must exceed win.")
    sp = int(float(split) * len(idx))
    te = sig[idx[sp:]]
    if len(te) == 0:
        raise ValueError("Evaluation window is empty for the given split.")
    return {
        "n_test": int(len(te)),
        "test_min": float(np.min(te)),
        "test_max": float(np.max(te)),
        "test_std": float(np.std(te)),
        "frac_zero": float(np.mean(te <= 0.0)),
    }


# ---------------------------------------------------------------------------
# Defect D1 fix: label-invariant evaluation, no-skill baselines, cycle mapping
# ---------------------------------------------------------------------------
def rul_from_normalized_time(
    tau_hat: ArrayLike,
    elapsed: ArrayLike,
    rul_cap: float | None = None,
    tau_floor: float = 0.02,
) -> FloatArray:
    """Convert normalized time estimate to remaining life ``t * (1 - tau_hat) / tau_hat``."""
    th = np.clip(np.asarray(tau_hat, dtype=np.float64), float(tau_floor), 1.0)
    rul = np.asarray(elapsed, dtype=np.float64) * (1.0 - th) / th
    if rul_cap is not None:
        rul = np.clip(rul, 0.0, float(rul_cap))
    return rul


def no_skill_baselines(
    tau_true: ArrayLike,
    tau_train: ArrayLike | None = None,
) -> dict[str, float]:
    """Compute reference errors in ``tau`` space that require no learning."""
    t = np.asarray(tau_true, dtype=np.float64)
    mid = 0.5 * (float(np.min(t)) + float(np.max(t)))
    width = float(np.max(t) - np.min(t))
    out = {
        "constant_mid": _rmse(np.full_like(t, mid), t),
        "constant_best": _rmse(np.full_like(t, float(np.mean(t))), t),
        "width": width,
        "width_over_sqrt12": width / float(np.sqrt(12.0)),
    }
    if tau_train is not None:
        tr = np.asarray(tau_train, dtype=np.float64)
        if tr.size > 0:
            out["train_mean"] = _rmse(np.full_like(t, float(np.mean(tr))), t)
    return out


def evaluate_label_invariant(
    pred: ArrayLike,
    tau_true: ArrayLike,
    g_grid: ArrayLike,
    tau_grid: ArrayLike,
    total_cycles: float | None = None,
    tau_train: ArrayLike | None = None,
) -> dict[str, Any]:
    """Evaluate predictions after inverting through their own target ``g``."""
    t_true = np.asarray(tau_true, dtype=np.float64)
    tau_hat = invert_label(pred, g_grid, tau_grid)
    ns = no_skill_baselines(t_true, tau_train=tau_train)
    rmse_tau = _rmse(tau_hat, t_true)
    out: dict[str, Any] = {
        "rmse_tau": rmse_tau,
        "mae_tau": _mae(tau_hat, t_true),
        "bias_tau": float(np.mean(tau_hat - t_true)),
        "noskill_constant_mid": ns["constant_mid"],
        "noskill_constant_best": ns["constant_best"],
        "beats_noskill": bool(rmse_tau < ns["constant_mid"]),
        "skill_score": float(1.0 - rmse_tau / (ns["constant_mid"] + 1e-12)),
        "tau_hat": tau_hat,
    }
    if total_cycles is not None:
        tc = float(total_cycles)
        out["rmse_rul_cycles"] = _rmse((1.0 - tau_hat) * tc, (1.0 - t_true) * tc)
    if "train_mean" in ns:
        out["noskill_train_mean"] = ns["train_mean"]
    return out


def cmapss_asymmetric_score(pred: ArrayLike, rul_true: ArrayLike) -> float:
    """Official asymmetric PHM08 / C-MAPSS score (late predictions penalized harder)."""
    d = np.asarray(pred, dtype=np.float64) - np.asarray(rul_true, dtype=np.float64)
    return float(
        np.sum(np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0))
    )


# ---------------------------------------------------------------------------
# Paired unit-level bootstrap (mirrors v35_unit_bootstrap.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BootstrapComparison:
    """Paired unit-level bootstrap comparison of two targets/horizons."""

    rmse_first: float
    rmse_second: float
    diff: float
    diff_ci: tuple[float, float]
    gain_pct: float
    gain_ci_pct: tuple[float, float]
    prob_first_lower: float
    n_units: int
    n_boot: int


def paired_unit_bootstrap(
    se_a: ArrayLike,
    se_b: ArrayLike,
    n_boot: int = 10000,
    seed: int = 42,
    block_size: int = 5000,
) -> BootstrapComparison:
    """Paired bootstrap over scored units comparing RMSE of method A vs B.

    Accepts either 1-D squared-error arrays of shape ``(n_units,)`` or 2-D arrays
    of shape ``(n_units, n_seeds)`` (averaged over seeds after taking RMSE per seed,
    matching Tables 6 and 8 in ``v35_unit_bootstrap.py``).
    """
    a = np.asarray(se_a, dtype=np.float64)
    b = np.asarray(se_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("se_a and se_b must have identical shapes.")
    if a.ndim == 1:
        a = a[:, None]
        b = b[:, None]
    if a.ndim != 2:
        raise ValueError("se_a and se_b must be 1-D or 2-D arrays.")

    n_units = a.shape[0]
    if n_units == 0:
        raise ValueError("At least 1 unit is required.")

    rmse_a = float(np.mean(np.sqrt(np.mean(a, axis=0))))
    rmse_b = float(np.mean(np.sqrt(np.mean(b, axis=0))))
    rng = np.random.default_rng(int(seed))

    draws_a = np.empty(int(n_boot), dtype=np.float64)
    draws_b = np.empty(int(n_boot), dtype=np.float64)
    for start in range(0, int(n_boot), int(block_size)):
        m = min(int(block_size), int(n_boot) - start)
        idx = rng.integers(0, n_units, size=(m, n_units))
        draws_a[start : start + m] = np.sqrt(a[idx].mean(axis=1)).mean(axis=1)
        draws_b[start : start + m] = np.sqrt(b[idx].mean(axis=1)).mean(axis=1)

    d = draws_a - draws_b
    g = 100.0 * (draws_b - draws_a) / np.maximum(draws_b, 1e-12)
    d_lo, d_hi = np.percentile(d, [2.5, 97.5])
    g_lo, g_hi = np.percentile(g, [2.5, 97.5])

    return BootstrapComparison(
        rmse_first=rmse_a,
        rmse_second=rmse_b,
        diff=rmse_a - rmse_b,
        diff_ci=(float(d_lo), float(d_hi)),
        gain_pct=100.0 * (rmse_b - rmse_a) / max(rmse_b, 1e-12),
        gain_ci_pct=(float(g_lo), float(g_hi)),
        prob_first_lower=float(np.mean(d < 0.0)),
        n_units=int(n_units),
        n_boot=int(n_boot),
    )
