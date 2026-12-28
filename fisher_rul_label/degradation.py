"""Degradation trajectory models and AIC/BIC/n_eff model selection.

Implements the candidate families from Sections 3.2 and 7.8 of Le & Nguyen (2026),
all normalized to satisfy ``y*(0) = 1`` (new) and ``y*(1) = 0`` (failed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize
from scipy.signal import savgol_filter

FloatArray = NDArray[np.float64]


def _as_tau(tau: ArrayLike) -> FloatArray:
    return np.asarray(tau, dtype=np.float64)


# ---------------------------------------------------------------------------
# Degradation trajectories: y*(0) = 1, y*(1) = 0
# ---------------------------------------------------------------------------
def y_linear(tau: ArrayLike) -> FloatArray:
    """Linear degradation curve ``1 - tau`` (Eq. 1)."""
    return 1.0 - _as_tau(tau)


def y_power(tau: ArrayLike, beta: float) -> FloatArray:
    """Power-law / Paris' law degradation ``1 - tau^beta`` (Eq. 4)."""
    t = np.clip(_as_tau(tau), 0.0, 1.0)
    return 1.0 - np.power(t, float(beta))


def y_exponential(tau: ArrayLike, alpha: float) -> FloatArray:
    """Exponential degradation ``(exp(-alpha*tau) - exp(-alpha)) / (1 - exp(-alpha))`` (Eq. 3).

    Smoothly reduces to ``1 - tau`` as ``alpha -> 0``.
    """
    t = _as_tau(tau)
    a = float(alpha)
    if abs(a) < 1e-8:
        # First-order Taylor: (1 - a*t - (1 - a)) / a = 1 - t
        return 1.0 - t
    denom = -np.expm1(-a)
    return (np.exp(-a * t) - np.exp(-a)) / denom


def y_stretched_exponential(tau: ArrayLike, alpha_b: float, b: float) -> FloatArray:
    """Stretched-exponential degradation (Eq. 5).

    ``y*(tau; alpha_b, b) = (exp(-alpha_b * tau^b) - exp(-alpha_b)) / (1 - exp(-alpha_b))``
    Smoothly reduces to the power law ``1 - tau^b`` as ``alpha_b -> 0``.
    """
    t = np.clip(_as_tau(tau), 0.0, 1.0)
    ab = float(alpha_b)
    bv = float(b)
    tb = np.power(t, bv)
    if abs(ab) < 1e-8:
        return 1.0 - tb
    denom = -np.expm1(-ab)
    return (np.exp(-ab * tb) - np.exp(-ab)) / denom


def y_logistic(tau: ArrayLike, k: float, t0: float) -> FloatArray:
    """Normalized logistic knee model with ``y*(0) = 1`` and ``y*(1) = 0`` (Section 7.8)."""
    t = _as_tau(tau)
    kv = float(k)
    t0v = float(t0)

    def _sig(x: FloatArray | float) -> Any:
        return 1.0 / (1.0 + np.exp(np.clip(kv * (np.asarray(x) - t0v), -700.0, 700.0)))

    s0 = float(_sig(0.0))
    s1 = float(_sig(1.0))
    denom = s0 - s1
    if abs(denom) < 1e-15:
        return 1.0 - t
    return (_sig(t) - s1) / denom


# ---------------------------------------------------------------------------
# Analytical derivatives dy*/dtau
# ---------------------------------------------------------------------------
def dy_linear(tau: ArrayLike) -> FloatArray:
    """Analytical derivative of ``y_linear``."""
    return np.full_like(_as_tau(tau), -1.0, dtype=np.float64)


def dy_power(tau: ArrayLike, beta: float) -> FloatArray:
    """Analytical derivative of ``y_power``."""
    t = np.clip(_as_tau(tau), 0.0, 1.0)
    bv = float(beta)
    if bv == 1.0:
        return np.full_like(t, -1.0, dtype=np.float64)
    out = np.zeros_like(t, dtype=np.float64)
    pos = t > 0.0
    out[pos] = -bv * np.power(t[pos], bv - 1.0)
    if bv < 1.0:
        out[~pos] = -np.inf
    return out


def dy_exponential(tau: ArrayLike, alpha: float) -> FloatArray:
    """Analytical derivative of ``y_exponential``."""
    t = _as_tau(tau)
    a = float(alpha)
    if abs(a) < 1e-8:
        return np.full_like(t, -1.0, dtype=np.float64)
    denom = -np.expm1(-a)
    return (-a * np.exp(-a * t)) / denom


def dy_stretched_exponential(tau: ArrayLike, alpha_b: float, b: float) -> FloatArray:
    """Analytical derivative of ``y_stretched_exponential``."""
    t = np.clip(_as_tau(tau), 0.0, 1.0)
    ab = float(alpha_b)
    bv = float(b)
    if abs(ab) < 1e-8:
        return dy_power(t, bv)
    denom = -np.expm1(-ab)
    out = np.zeros_like(t, dtype=np.float64)
    pos = t > 0.0
    tp = t[pos]
    out[pos] = (-ab * bv * np.power(tp, bv - 1.0) * np.exp(-ab * np.power(tp, bv))) / denom
    if bv == 1.0:
        out[~pos] = (-ab * 1.0) / denom
    elif bv < 1.0:
        out[~pos] = -np.inf
    return out


def dy_logistic(tau: ArrayLike, k: float, t0: float) -> FloatArray:
    """Analytical derivative of ``y_logistic``."""
    t = _as_tau(tau)
    kv = float(k)
    t0v = float(t0)

    def _sig(x: FloatArray | float) -> Any:
        return 1.0 / (1.0 + np.exp(np.clip(kv * (np.asarray(x) - t0v), -700.0, 700.0)))

    s0 = float(_sig(0.0))
    s1 = float(_sig(1.0))
    denom = s0 - s1
    if abs(denom) < 1e-15:
        return np.full_like(t, -1.0, dtype=np.float64)
    st = _sig(t)
    return (-kv * st * (1.0 - st)) / denom


# ---------------------------------------------------------------------------
# Model registry & selection (mirrors e8_model_selection.py bounds/starts)
# ---------------------------------------------------------------------------
DEGRADATION_MODELS: dict[str, dict[str, Any]] = {
    "linear": {
        "func": y_linear,
        "deriv": dy_linear,
        "param_names": (),
        "npar": 0,
    },
    "power": {
        "func": y_power,
        "deriv": dy_power,
        "param_names": ("beta",),
        "npar": 1,
        "bounds": ([1e-3], [200.0]),
        "x0": [[v] for v in (0.1, 0.3, 0.7, 1.0, 2.0, 4.0, 8.0, 20.0, 60.0, 150.0)],
    },
    "exp": {
        "func": y_exponential,
        "deriv": dy_exponential,
        "param_names": ("alpha",),
        "npar": 1,
        "bounds": ([1e-3], [200.0]),
        "x0": [[v] for v in (0.05, 0.5, 1.5, 3.0, 6.0, 12.0, 25.0, 60.0, 150.0)],
    },
    "stretched": {
        "func": y_stretched_exponential,
        "deriv": dy_stretched_exponential,
        "param_names": ("alpha_b", "b"),
        "npar": 2,
        "bounds": ([1e-3, 1e-2], [200.0, 20.0]),
        "x0": [
            [a, b]
            for a in (1.0, 3.0, 8.0, 15.0, 50.0)
            for b in (0.4, 0.7, 1.0, 1.8, 3.0, 8.0)
        ],
    },
    "logistic": {
        "func": y_logistic,
        "deriv": dy_logistic,
        "param_names": ("k", "t0"),
        "npar": 2,
        "bounds": ([1.0, 0.01], [600.0, 0.995]),
        "x0": [
            [k, t]
            for k in (2.0, 5.0, 10.0, 25.0, 60.0, 200.0)
            for t in (0.15, 0.3, 0.5, 0.7, 0.85, 0.95)
        ],
    },
}

DEFAULT_FAMILIES: tuple[str, ...] = ("linear", "power", "exp", "stretched", "logistic")


def resolve_degradation_callable(
    family: str | Callable[..., FloatArray],
) -> tuple[Callable[..., FloatArray], Callable[..., FloatArray] | None]:
    """Return ``(func, analytic_deriv_or_None)`` for a family name or custom callable."""
    if callable(family):
        return family, None
    key = family.lower()
    if key == "exponential":
        key = "exp"
    elif key == "stretched_exponential":
        key = "stretched"
    if key not in DEGRADATION_MODELS:
        raise ValueError(
            f"Unknown degradation family {family!r}. "
            f"Expected one of {sorted(DEGRADATION_MODELS)} or a callable."
        )
    spec = DEGRADATION_MODELS[key]
    return spec["func"], spec["deriv"]


def _normalize_family_name(family: str) -> str:
    key = family.lower()
    if key == "exponential":
        return "exp"
    if key == "stretched_exponential":
        return "stretched"
    if key not in DEGRADATION_MODELS:
        raise ValueError(
            f"Unknown degradation family {family!r}. "
            f"Expected one of {sorted(DEGRADATION_MODELS)}."
        )
    return key


@dataclass(frozen=True)
class DegradationFit:
    """Summary of one fitted degradation trajectory family (Section 7.8)."""

    family: str
    params: dict[str, float]
    sse: float
    r2: float
    aic: float
    aicc: float
    bic: float
    akaike_weight: float
    rho1: float
    n_eff: float
    aic_eff: float
    at_bound: bool
    rank: int


def _residual_diagnostics(resid: FloatArray, n_par: int) -> tuple[float, float, float, float, float, float]:
    n = len(resid)
    sse = float(np.sum(resid ** 2))
    k_eff = n_par + 1
    ll_term = n * float(np.log(max(sse, 1e-300) / max(n, 1)))
    aic = ll_term + 2.0 * k_eff
    if n - k_eff - 1 > 0:
        aicc = aic + (2.0 * k_eff * (k_eff + 1)) / (n - k_eff - 1)
    else:
        aicc = float("inf")
    bic = ll_term + k_eff * float(np.log(max(n, 1)))

    if n >= 3:
        r0 = resid[:-1] - np.mean(resid[:-1])
        r1 = resid[1:] - np.mean(resid[1:])
        denom = float(np.sqrt(np.sum(r0 ** 2) * np.sum(r1 ** 2)))
        rho1 = float(np.sum(r0 * r1) / denom) if denom > 1e-15 else 0.0
    else:
        rho1 = 0.0
    rho1_clip = float(np.clip(rho1, -0.99, 0.99))
    n_eff = float(np.clip(n * (1.0 - rho1_clip) / (1.0 + rho1_clip), 1.0, float(n)))
    aic_eff = n_eff * float(np.log(max(sse, 1e-300) / max(n, 1))) + 2.0 * k_eff
    return sse, aic, aicc, bic, rho1, n_eff, aic_eff  # type: ignore[return-value]


def fit_degradation_model(
    tau: ArrayLike,
    y: ArrayLike,
    family: str = "power",
) -> DegradationFit:
    """Fit a single parametric degradation model via multi-start bounded NLS."""
    key = _normalize_family_name(family)
    t = np.asarray(tau, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if t.ndim != 1 or yv.ndim != 1 or len(t) != len(yv):
        raise ValueError("tau and y must be 1-D arrays of equal length.")
    if len(t) < 2:
        raise ValueError("At least 2 points are required to fit a degradation model.")

    spec = DEGRADATION_MODELS[key]
    func = spec["func"]
    pnames: tuple[str, ...] = spec["param_names"]
    npar: int = spec["npar"]

    if npar == 0:
        pred = func(t)
        params: dict[str, float] = {}
        at_bound = False
    else:
        lo = np.asarray(spec["bounds"][0], dtype=np.float64)
        hi = np.asarray(spec["bounds"][1], dtype=np.float64)
        best_sse = float("inf")
        best_x = np.asarray(spec["x0"][0], dtype=np.float64)
        for x0 in spec["x0"]:
            x0_arr = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
            try:
                res = optimize.least_squares(
                    lambda th: func(t, *th) - yv,
                    x0=x0_arr,
                    bounds=(lo, hi),
                    method="trf",
                )
                sse_try = float(np.sum(res.fun ** 2))
                if np.isfinite(sse_try) and sse_try < best_sse:
                    best_sse = sse_try
                    best_x = res.x
            except Exception:
                continue
        params = {nm: float(val) for nm, val in zip(pnames, best_x)}
        pred = func(t, *best_x)
        tol = 1e-4
        at_bound = bool(
            np.any(best_x <= lo * (1.0 + tol) + 1e-9)
            or np.any(best_x >= hi * (1.0 - tol))
        )

    resid = yv - pred
    sse, aic, aicc, bic, rho1, n_eff, aic_eff = _residual_diagnostics(resid, npar)  # type: ignore[misc]
    tss = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - sse / (tss + 1e-300) if tss > 0.0 else 1.0

    return DegradationFit(
        family=key,
        params=params,
        sse=sse,
        r2=float(r2),
        aic=aic,
        aicc=aicc,
        bic=bic,
        akaike_weight=1.0,
        rho1=rho1,
        n_eff=n_eff,
        aic_eff=aic_eff,
        at_bound=at_bound,
        rank=1,
    )


def select_degradation_model(
    tau: ArrayLike,
    y: ArrayLike,
    families: Sequence[str] = DEFAULT_FAMILIES,
) -> list[DegradationFit]:
    """Fit candidate degradation families and rank them by AIC (Section 7.8)."""
    if not families:
        raise ValueError("families must be non-empty.")
    fits = [fit_degradation_model(tau, y, family=fam) for fam in families]
    fits.sort(key=lambda f: f.aic)
    min_aic = fits[0].aic
    raw_w = np.array([np.exp(-0.5 * min(f.aic - min_aic, 700.0)) for f in fits], dtype=np.float64)
    total_w = float(np.sum(raw_w)) or 1.0
    ranked: list[DegradationFit] = []
    for idx, (f, w) in enumerate(zip(fits, raw_w / total_w), start=1):
        ranked.append(
            DegradationFit(
                family=f.family,
                params=f.params,
                sse=f.sse,
                r2=f.r2,
                aic=f.aic,
                aicc=f.aicc,
                bic=f.bic,
                akaike_weight=float(w),
                rho1=f.rho1,
                n_eff=f.n_eff,
                aic_eff=f.aic_eff,
                at_bound=f.at_bound,
                rank=idx,
            )
        )
    return ranked


def fit_empirical_curve(
    tau: ArrayLike,
    y: ArrayLike,
    n_grid: int = 1000,
    smooth_window: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Construct a smooth, monotone non-increasing empirical curve on ``[0, 1]``.

    Returns ``(tau_grid, y_grid)`` normalized so ``y_grid[0] == 1.0`` and ``y_grid[-1] == 0.0``.
    """
    t = np.asarray(tau, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if t.ndim != 1 or yv.ndim != 1 or len(t) != len(yv) or len(t) < 2:
        raise ValueError("tau and y must be 1-D arrays of equal length >= 2.")
    order = np.argsort(t)
    t_s = t[order]
    y_s = yv[order]

    # Collapse duplicate tau values by averaging.
    uniq_t, inv = np.unique(t_s, return_inverse=True)
    y_u = np.zeros_like(uniq_t)
    counts = np.zeros_like(uniq_t)
    np.add.at(y_u, inv, y_s)
    np.add.at(counts, inv, 1.0)
    y_u /= np.maximum(counts, 1.0)

    tau_grid = np.linspace(0.0, 1.0, int(n_grid))
    yg = np.interp(tau_grid, uniq_t, y_u)
    if smooth_window is not None and smooth_window >= 5:
        w = int(smooth_window)
        if w % 2 == 0:
            w += 1
        w = min(w, len(yg) if len(yg) % 2 == 1 else len(yg) - 1)
        if w >= 5:
            yg = savgol_filter(yg, w, polyorder=min(3, w - 2))

    # Enforce monotone non-increasing envelope and exact endpoints [1, 0].
    yg = np.minimum.accumulate(yg)
    span = float(yg[0] - yg[-1])
    if span <= 1e-12:
        return tau_grid, 1.0 - tau_grid
    yg = (yg - yg[-1]) / span
    return tau_grid, np.clip(yg, 0.0, 1.0)


def evaluate_model(
    family: str | Callable[..., FloatArray],
    tau: ArrayLike,
    params: Mapping[str, float] | None = None,
) -> FloatArray:
    """Evaluate a degradation family or custom callable with optional keyword parameters."""
    func, _ = resolve_degradation_callable(family)
    kw = dict(params) if params is not None else {}
    return np.asarray(func(_as_tau(tau), **kw), dtype=np.float64)
