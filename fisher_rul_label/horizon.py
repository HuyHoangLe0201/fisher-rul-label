"""Two-region prediction risk and optimal clipping horizon solvers.

Implements Sections 6.2, 6.3, 7.3, and 7.4 of Le & Nguyen (2026) (Eqs. 19–21).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TwoRegionRiskResult:
    """Decomposition of label-invariant risk into unresolvable and resolved sets (Eq. 19)."""

    total_risk: float
    unresolvable_risk: float
    resolved_risk: float
    unresolvable_mass: float
    centroid: float | None


def two_region_risk(
    g: ArrayLike,
    tau: ArrayLike,
    sigma_eps: ArrayLike | float,
) -> TwoRegionRiskResult:
    """Evaluate the first-order two-region prediction risk ``R[g]`` (Eq. 19).

    ``U = {tau : |g'(tau)| < sigma_eps(tau)}``
    ``R[g] = int_U (tau - tau_bar_U)^2 dtau + int_{[0,1]\\U} sigma_eps(tau)^2 / g'(tau)^2 dtau``
    """
    t = np.asarray(tau, dtype=np.float64)
    gv = np.asarray(g, dtype=np.float64)
    if t.ndim != 1 or gv.shape != t.shape or len(t) < 2:
        raise ValueError("g and tau must be matching 1-D arrays of length >= 2.")
    sig = np.broadcast_to(np.asarray(sigma_eps, dtype=np.float64), t.shape)
    gp = np.abs(np.gradient(gv, t))
    unres_mask = gp < sig

    dt = np.diff(t)
    weights = np.empty_like(t)
    weights[0] = 0.5 * dt[0]
    weights[-1] = 0.5 * dt[-1]
    if len(t) > 2:
        weights[1:-1] = 0.5 * (dt[:-1] + dt[1:])

    u_mass = float(np.sum(weights[unres_mask]))
    if u_mass > 0.0:
        centroid: float | None = float(np.sum(weights[unres_mask] * t[unres_mask]) / u_mass)
        u_risk = float(np.sum(weights[unres_mask] * ((t[unres_mask] - centroid) ** 2)))
    else:
        centroid = None
        u_risk = 0.0

    res_mask = ~unres_mask
    if np.any(res_mask):
        r_integrand = np.zeros_like(t)
        r_integrand[res_mask] = (sig[res_mask] / np.maximum(gp[res_mask], 1e-12)) ** 2
        r_risk = float(np.sum(weights[res_mask] * r_integrand[res_mask]))
    else:
        r_risk = 0.0

    return TwoRegionRiskResult(
        total_risk=u_risk + r_risk,
        unresolvable_risk=u_risk,
        resolved_risk=r_risk,
        unresolvable_mass=u_mass,
        centroid=centroid,
    )


def coverage_floor_rmse(rul: ArrayLike, rmax: float) -> float:
    """RMSE floor incurred by clipping true remaining life at ``rmax``."""
    r = np.asarray(rul, dtype=np.float64)
    return float(np.sqrt(np.mean((r - np.minimum(r, float(rmax))) ** 2)))


def estimate_model_quality_eps(
    pred: ArrayLike,
    rul_true: ArrayLike,
    rmax: float,
    weights: ArrayLike | None = None,
) -> float:
    """Estimate normalized estimation-noise scalar ``eps`` (Section 7.3).

    ``eps = sqrt(max(MSE - floor^2, 0)) / R_max``.
    """
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(rul_true, dtype=np.float64)
    h = float(rmax)
    if h <= 0.0:
        raise ValueError("rmax must be positive.")
    se = (p - r) ** 2
    floor_se = (r - np.minimum(r, h)) ** 2
    if weights is None:
        mse = float(np.mean(se))
        floor2 = float(np.mean(floor_se))
    else:
        w = np.asarray(weights, dtype=np.float64)
        mse = float(np.average(se, weights=w))
        floor2 = float(np.average(floor_se, weights=w))
    return math.sqrt(max(mse - floor2, 0.0)) / h


def solve_optimal_horizon(
    eps: float,
    rul_distribution: ArrayLike,
    r_min: float = 1.0,
    r_max: float | None = None,
) -> float:
    """Solve the cycle-space optimal clipping-horizon condition (Eq. 20).

    ``eps^2 * R_max = E[(R - R_max)_+]``.
    """
    dist = np.asarray(rul_distribution, dtype=np.float64)
    if dist.size == 0:
        raise ValueError("rul_distribution must be non-empty.")
    ev = float(eps)
    max_r = float(np.max(dist))
    if ev <= 0.0:
        return max_r

    def _residual(x: float) -> float:
        return (ev ** 2) * x - float(np.mean(np.maximum(dist - x, 0.0)))

    lo = float(r_min)
    if _residual(lo) >= 0.0:
        return lo
    hi = float(r_max) if r_max is not None else max(4.0 * max_r + 10.0, lo + 1.0)
    while _residual(hi) < 0.0:
        hi *= 2.0
    return float(brentq(_residual, lo, hi))


@dataclass(frozen=True)
class TauHorizonResult:
    """Closed-form tau-space optimal clipping horizon (Eq. 21)."""

    tau0: float
    rmax_frac: float
    min_risk: float


def solve_optimal_horizon_tau(delta: float) -> TauHorizonResult:
    """Solve the normalized-time clipping horizon condition (Eq. 21).

    ``tau0 / (1 - tau0) = 2 * sqrt(3) * delta``, minimizing
    ``R(tau0) = tau0^3 / 12 + delta^2 * (1 - tau0)^3``.
    """
    d = float(delta)
    if d < 0.0:
        raise ValueError("delta must be non-negative.")
    c = 2.0 * math.sqrt(3.0) * d
    tau0 = c / (1.0 + c)
    rmax_frac = 1.0 - tau0
    min_risk = (tau0 ** 3) / 12.0 + (d ** 2) * ((1.0 - tau0) ** 3)
    return TauHorizonResult(tau0=tau0, rmax_frac=rmax_frac, min_risk=min_risk)


def estimate_labelfree_rul_distribution(
    train_lifetimes: ArrayLike,
    test_elapsed: ArrayLike,
    samples_per_unit: int = 4000,
) -> FloatArray:
    """Estimate conditional remaining-life distribution from training lifetimes (Section 7.3).

    For each observed test unit with elapsed age ``t_i``, draws the empirical conditional
    support ``{T_j - t_i : T_j > t_i}`` weighted equally across test units (mirrors ``v30``).
    """
    life = np.asarray(train_lifetimes, dtype=np.float64)
    seen = np.asarray(test_elapsed, dtype=np.float64)
    if life.size == 0 or seen.size == 0:
        raise ValueError("train_lifetimes and test_elapsed must be non-empty.")
    m = int(samples_per_unit)
    out = []
    for t in seen:
        r = life[life > t] - t
        if len(r) == 0:
            r = np.array([1.0], dtype=np.float64)
        reps = m // len(r) + 1
        out.append(np.repeat(r, reps)[:m])
    return np.concatenate(out)


@dataclass(frozen=True)
class HorizonCalibrationResult:
    """Result of held-out validation horizon calibration (Section 7.3 / v34)."""

    mode: str
    horizons: tuple[float, ...]
    eps_by_horizon: dict[float, float]
    solved_by_horizon: dict[float, float]
    lo: int
    hi: int
    r_max_star: int


def _matched_arrays(
    pred: FloatArray,
    rul: FloatArray,
    target_dist: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    rounded_dist = np.round(target_dist).astype(np.int64)
    vals, counts = np.unique(rounded_dist, return_counts=True)
    count_map = dict(zip(vals.tolist(), counts.tolist()))
    r_int = np.round(rul).astype(np.int64)
    mask = np.isin(r_int, vals)
    if not np.any(mask):
        return pred, rul, np.ones_like(rul)
    w = np.array([float(count_map[int(rv)]) for rv in r_int[mask]], dtype=np.float64)
    return pred[mask], rul[mask], w


def calibrate_horizon_from_validation(
    val_records: Sequence[Mapping[str, Any]],
    target_rul_distribution: ArrayLike,
    calibration_horizons: Sequence[float] | None = None,
    mode: str = "matched",
) -> HorizonCalibrationResult:
    """Calibrate ``R_max`` from held-out training units without touching test errors.

    Parameters
    ----------
    val_records:
        Iterable of records (dicts or mappings), each containing keys:
        ``"seed"``, ``"rmax"``, ``"rul"`` (array), ``"pred"`` (array).
    target_rul_distribution:
        Remaining-life distribution ``R`` used in Eq. (20) (and for ``mode="matched"``
        weighting of held-out scoring points).
    calibration_horizons:
        Optional subset of horizons to use; defaults to all sorted ``rmax`` values present.
    mode:
        One of ``"matched"`` (primary rule in ``v34_preregistration.txt``),
        ``"every"`` (all held-out windows), or ``"subcap"`` (windows with ``rul <= rmax``).
    """
    if mode not in {"matched", "every", "subcap"}:
        raise ValueError(f"mode must be 'matched', 'every', or 'subcap', got {mode!r}.")
    dist = np.asarray(target_rul_distribution, dtype=np.float64)

    grouped: dict[float, list[float]] = {}
    for rec in val_records:
        h = float(rec["rmax"])
        if calibration_horizons is not None and h not in {float(x) for x in calibration_horizons}:
            continue
        p = np.asarray(rec["pred"], dtype=np.float64)
        r = np.asarray(rec["rul"], dtype=np.float64)
        if mode == "matched":
            pm, rm, wm = _matched_arrays(p, r, dist)
            eps = estimate_model_quality_eps(pm, rm, h, weights=wm)
        elif mode == "every":
            eps = estimate_model_quality_eps(p, r, h)
        else:
            mask = r <= h
            if not np.any(mask):
                continue
            eps = estimate_model_quality_eps(p[mask], r[mask], h)
        grouped.setdefault(h, []).append(eps)

    if not grouped:
        raise ValueError("No matching validation records found for the requested horizons.")

    hs = tuple(sorted(grouped))
    eps_by_h = {h: float(np.mean(grouped[h])) for h in hs}
    solved_by_h = {
        h: solve_optimal_horizon(eps_by_h[h], dist)
        for h in hs
        if eps_by_h[h] > 0.0
    }
    if not solved_by_h:
        raise ValueError("All estimated eps values were zero; cannot solve finite horizon.")

    xs = list(solved_by_h.values())
    lo = math.floor(min(xs))
    hi = math.ceil(max(xs))
    r_max_star = math.floor((lo + hi) / 2.0 + 0.5)
    return HorizonCalibrationResult(
        mode=mode,
        horizons=hs,
        eps_by_horizon=eps_by_h,
        solved_by_horizon=solved_by_h,
        lo=lo,
        hi=hi,
        r_max_star=r_max_star,
    )
