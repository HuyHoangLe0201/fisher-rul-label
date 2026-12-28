"""Fisher information, Theorem 1 optimal labels, Theorem 2 exact cost ratio, and screening.

Implements Sections 4, 5, 6.1, and 8.1 of Le & Nguyen (2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

from .degradation import (
    fit_empirical_curve,
    resolve_degradation_callable,
    select_degradation_model,
    y_linear,
)

FloatArray = NDArray[np.float64]

# Exact CV_{sqrt(I)} boundaries corresponding to J_lin / J_opt = 1.03 and 1.25 (Section 5.5)
MINIMAL_CV_BOUND = 0.173
MODERATE_CV_BOUND = 0.500


# ---------------------------------------------------------------------------
# Observation-noise variance profiles sigma^2(tau)
# ---------------------------------------------------------------------------
def sigma2_constant(tau: ArrayLike, sigma0: float = 1.0) -> FloatArray:
    """Homoscedastic noise variance ``sigma0^2`` (Corollary 1)."""
    t = np.asarray(tau, dtype=np.float64)
    return np.full_like(t, float(sigma0) ** 2, dtype=np.float64)


def sigma2_power_growth(
    tau: ArrayLike,
    sigma0: float = 1.0,
    c: float = 0.0,
    p: float = 2.0,
) -> FloatArray:
    """Heteroscedastic noise variance ``sigma0^2 * (1 + c * tau^p)`` (Corollary 3)."""
    t = np.asarray(tau, dtype=np.float64)
    return (float(sigma0) ** 2) * (1.0 + float(c) * np.power(np.maximum(t, 0.0), float(p)))


# ---------------------------------------------------------------------------
# Fisher information & Theorem 1 optimal label
# ---------------------------------------------------------------------------
def fisher_information(
    y: str | Callable[..., FloatArray] | ArrayLike,
    tau: ArrayLike,
    sigma2: Callable[[FloatArray], FloatArray] | ArrayLike | None = None,
    include_spread_term: bool = False,
    **params: Any,
) -> FloatArray:
    """Compute Fisher information ``I(tau)`` along a degradation trajectory (Eq. 7).

    Parameters
    ----------
    y:
        Degradation family name (e.g., ``"power"``), callable ``y(tau, **params)``,
        or 1-D array already evaluated on ``tau``.
    tau:
        1-D strictly increasing grid on ``[0, 1]``.
    sigma2:
        Optional noise-variance callable ``sigma2(tau)`` or array matching ``tau``.
        If ``None``, constant unit variance is assumed.
    include_spread_term:
        If ``True`` and ``sigma2`` is given, adds the Gaussian variance-gradient term
        ``0.5 * (d ln sigma^2 / dtau)^2`` (Section 5.3 / Section 7.2).
    """
    t = np.asarray(tau, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("tau must be a 1-D array with at least 2 points.")

    if isinstance(y, str) or callable(y):
        func, deriv = resolve_degradation_callable(y)
        if deriv is not None:
            dy = np.asarray(deriv(t, **params), dtype=np.float64)
            # Replace isolated endpoint infinities (e.g. power law with beta < 1 at tau=0)
            # only if using finite-grid quadrature downstream? Keep exact values here if finite.
            if not np.all(np.isfinite(dy)):
                yv = np.asarray(func(t, **params), dtype=np.float64)
                dy = np.gradient(yv, t)
        else:
            yv = np.asarray(func(t, **params), dtype=np.float64)
            dy = np.gradient(yv, t)
    else:
        yv = np.asarray(y, dtype=np.float64)
        if yv.shape != t.shape:
            raise ValueError("Array y must have the same shape as tau.")
        dy = np.gradient(yv, t)

    info = dy ** 2
    if sigma2 is not None:
        s2 = np.asarray(sigma2(t) if callable(sigma2) else sigma2, dtype=np.float64)
        if s2.shape != t.shape:
            raise ValueError("sigma2 must have the same shape as tau.")
        s2_safe = np.maximum(s2, 1e-12)
        info = info / s2_safe
        if include_spread_term:
            d_log_s2 = np.gradient(np.log(s2_safe), t)
            info = info + 0.5 * (d_log_s2 ** 2)
    return info


def optimal_label_from_fisher(info: ArrayLike, tau: ArrayLike) -> FloatArray:
    """Construct Theorem 1 optimal target via backward Fisher-Rao arc length (Eq. 12).

    ``g*(tau) = int_tau^1 sqrt(I(s)) ds / int_0^1 sqrt(I(s)) ds``.
    """
    I_arr = np.asarray(info, dtype=np.float64)
    t = np.asarray(tau, dtype=np.float64)
    if I_arr.shape != t.shape or t.ndim != 1 or len(t) < 2:
        raise ValueError("info and tau must be matching 1-D arrays with length >= 2.")
    sq_i = np.sqrt(np.maximum(I_arr, 0.0))
    cum = integrate.cumulative_trapezoid(sq_i, t, initial=0.0)
    total = float(cum[-1])
    if total <= 1e-15:
        return 1.0 - t
    g = np.clip((total - cum) / total, 0.0, 1.0)
    g[0] = 1.0
    g[-1] = 0.0
    return g


def optimal_label(
    y: str | Callable[..., FloatArray] | ArrayLike,
    tau: ArrayLike,
    sigma2: Callable[[FloatArray], FloatArray] | ArrayLike | None = None,
    include_spread_term: bool = False,
    **params: Any,
) -> FloatArray:
    """Compute Theorem 1 optimal target ``g*(tau)`` directly from ``y`` and ``sigma2``."""
    info = fisher_information(
        y,
        tau,
        sigma2=sigma2,
        include_spread_term=include_spread_term,
        **params,
    )
    return optimal_label_from_fisher(info, tau)


def piecewise_linear_label(
    tau: ArrayLike,
    rmax_frac: float = 0.8,
    normalize: bool = False,
) -> FloatArray:
    """Piecewise-linear clipped target ``min(rmax_frac, 1 - tau)``.

    When ``normalize=True``, rescales into ``[0, 1]`` as ``min(1, (1 - tau) / rmax_frac)``.
    """
    t = np.asarray(tau, dtype=np.float64)
    r = float(rmax_frac)
    if r <= 0.0 or r > 1.0:
        raise ValueError("rmax_frac must lie in (0, 1].")
    clipped = np.minimum(r, np.maximum(1.0 - t, 0.0))
    return clipped / r if normalize else clipped


def physics_blend_label(
    y: str | Callable[..., FloatArray] | ArrayLike,
    tau: ArrayLike,
    lam: float | None = None,
    gamma: float | None = None,
    **params: Any,
) -> FloatArray:
    """Convex combination of linear and physics targets (Eq. 16).

    Supply either ``lam >= 0`` (PINN residual weight, ``gamma = lam / (1 + lam)``)
    or ``gamma in [0, 1]``.
    """
    if (lam is None) == (gamma is None):
        raise ValueError("Specify exactly one of lam or gamma.")
    if lam is not None:
        lv = float(lam)
        if lv < 0.0:
            raise ValueError("lam must be non-negative.")
        gv = lv / (1.0 + lv)
    else:
        gv = float(gamma)  # type: ignore[arg-type]
        if not 0.0 <= gv <= 1.0:
            raise ValueError("gamma must lie in [0, 1].")

    t = np.asarray(tau, dtype=np.float64)
    if isinstance(y, str) or callable(y):
        func, _ = resolve_degradation_callable(y)
        y_star = np.asarray(func(t, **params), dtype=np.float64)
    else:
        y_star = np.asarray(y, dtype=np.float64)
    return (1.0 - gv) * y_linear(t) + gv * y_star


# ---------------------------------------------------------------------------
# Diagnostics: Proposition 1, Eq. 2, Eq. 8, Theorem 2 exact CV_sqrt(I)
# ---------------------------------------------------------------------------
def delta_powerlaw(beta: float) -> float:
    """Closed-form misspecification gap for ``y* = 1 - tau^beta`` (Proposition 1, Eq. 6)."""
    b = float(beta)
    if b <= -0.5:
        raise ValueError("beta must exceed -0.5 for finite misspecification gap.")
    return 1.0 / (2.0 * b + 1.0) - 2.0 / (b + 2.0) + 1.0 / 3.0


def misspecification_gap(
    y: str | Callable[..., FloatArray] | ArrayLike,
    label: Callable[[FloatArray], FloatArray] | ArrayLike | None = None,
    tau: ArrayLike | None = None,
    **params: Any,
) -> float:
    """Compute ``Delta(y_tilde, y*) = int_0^1 [y_tilde(tau) - y*(tau)]^2 dtau`` (Eq. 2)."""
    t = np.linspace(0.0, 1.0, 4000) if tau is None else np.asarray(tau, dtype=np.float64)
    if isinstance(y, str) or callable(y):
        func, _ = resolve_degradation_callable(y)
        y_star = np.asarray(func(t, **params), dtype=np.float64)
    else:
        y_star = np.asarray(y, dtype=np.float64)
    if label is None:
        y_tilde = y_linear(t)
    elif callable(label):
        y_tilde = np.asarray(label(t), dtype=np.float64)
    else:
        y_tilde = np.asarray(label, dtype=np.float64)
    return float(np.trapezoid((y_tilde - y_star) ** 2, t))


def mismatch_functional(g: ArrayLike, info: ArrayLike, tau: ArrayLike) -> float:
    """Information-resolution mismatch functional ``J[g] = int_0^1 I / |g'| dtau`` (Eq. 8)."""
    t = np.asarray(tau, dtype=np.float64)
    gv = np.asarray(g, dtype=np.float64)
    iv = np.asarray(info, dtype=np.float64)
    gp = np.maximum(np.abs(np.gradient(gv, t)), 1e-12)
    return float(np.trapezoid(iv / gp, t))


def cv_sqrt_fisher(info: ArrayLike, tau: ArrayLike) -> float:
    """Exact coefficient of variation ``CV_{sqrt(I)}`` (Theorem 2, Eq. 14)."""
    t = np.asarray(tau, dtype=np.float64)
    iv = np.maximum(np.asarray(info, dtype=np.float64), 0.0)
    e_i = float(np.trapezoid(iv, t))
    e_sqrt = float(np.trapezoid(np.sqrt(iv), t))
    if e_sqrt <= 1e-15:
        return 0.0
    var_sqrt = max(e_i - e_sqrt ** 2, 0.0)
    return float(np.sqrt(var_sqrt) / e_sqrt)


def cost_ratio(info: ArrayLike, tau: ArrayLike) -> float:
    """Exact cost ratio ``J_lin / J_opt = 1 + CV_{sqrt(I)}^2`` (Theorem 2, Eq. 14)."""
    cv = cv_sqrt_fisher(info, tau)
    return 1.0 + cv ** 2


def cv_sqrt_powerlaw(beta: float) -> float:
    """Closed-form ``CV_{sqrt(I)} = |beta - 1| / sqrt(2*beta - 1)`` (Eq. 15)."""
    b = float(beta)
    if b <= 0.5:
        raise ValueError("beta must exceed 0.5 for finite CV_{sqrt(I)}.")
    return abs(b - 1.0) / float(np.sqrt(2.0 * b - 1.0))


def cost_ratio_powerlaw(beta: float) -> float:
    """Closed-form ``J_lin / J_opt = beta^2 / (2*beta - 1)`` (Eq. 15)."""
    b = float(beta)
    if b <= 0.5:
        raise ValueError("beta must exceed 0.5 for finite cost ratio.")
    return (b ** 2) / (2.0 * b - 1.0)


def cost_ratio_exponential(alpha: float) -> float:
    """Closed-form ``J_lin / J_opt = (alpha/2) * (1 + e^-alpha) / (1 - e^-alpha)`` (Section 5.4)."""
    a = float(alpha)
    if abs(a) < 1e-8:
        return 1.0
    return 0.5 * a * (1.0 + float(np.exp(-a))) / float(-np.expm1(-a))


@dataclass(frozen=True)
class ScreeningResult:
    """Pre-training label-sensitivity screen (Sections 5.5 and 8.1 Step 1)."""

    cv_sqrt_i: float
    cost_ratio: float
    misspecification_gap: float
    regime: str
    guidance: str


def screen_label_sensitivity(
    y: str | Callable[..., FloatArray] | ArrayLike,
    tau: ArrayLike | None = None,
    sigma2: Callable[[FloatArray], FloatArray] | ArrayLike | None = None,
    include_spread_term: bool = False,
    **params: Any,
) -> ScreeningResult:
    """Screen whether a linear target incurs meaningful Fisher-mismatch cost.

    Regimes follow Section 5.5:
      - ``"minimal"``     : ``CV_{sqrt(I)} <= 0.173`` (``J_lin / J_opt <= 1.03``)
      - ``"moderate"``    : ``0.173 < CV_{sqrt(I)} <= 0.500`` (``<= 1.25``)
      - ``"substantial"`` : ``CV_{sqrt(I)} > 0.500`` (``> 1.25``)
    """
    t = np.linspace(0.0, 1.0, 4000) if tau is None else np.asarray(tau, dtype=np.float64)
    info = fisher_information(
        y,
        t,
        sigma2=sigma2,
        include_spread_term=include_spread_term,
        **params,
    )
    cv = cv_sqrt_fisher(info, t)
    ratio = 1.0 + cv ** 2
    gap = misspecification_gap(y, label=None, tau=t, **params)

    if cv <= MINIMAL_CV_BOUND:
        regime = "minimal"
        guidance = (
            "Linear target is already near-optimal in the mismatch functional "
            "(CV_sqrt(I) <= 0.173, cost ratio <= 1.03)."
        )
    elif cv <= MODERATE_CV_BOUND:
        regime = "moderate"
        guidance = (
            "Moderate mismatch; a Fisher-aligned or tuned clipped target may help "
            "if per-unit degradation parameters (and noise profile) are accurate."
        )
    else:
        regime = "substantial"
        guidance = (
            "Substantial mismatch (CV_sqrt(I) > 0.500). Screen does not guarantee "
            "accuracy gain without accurate per-unit parameters; calibrate R_max "
            "via Eq. (20) if using a clipped target."
        )

    return ScreeningResult(
        cv_sqrt_i=cv,
        cost_ratio=ratio,
        misspecification_gap=gap,
        regime=regime,
        guidance=guidance,
    )


# ---------------------------------------------------------------------------
# Monotone label inversion
# ---------------------------------------------------------------------------
def invert_label(pred: ArrayLike, g_grid: ArrayLike, tau_grid: ArrayLike) -> FloatArray:
    """Map label-space predictions back to normalized time ``tau``.

    Flat stretches of ``g_grid`` (e.g., clipped targets) are resolved to the midpoint
    (centroid) of the flat region, which minimizes squared error in ``tau``.
    """
    g = np.asarray(g_grid, dtype=np.float64)
    t = np.asarray(tau_grid, dtype=np.float64)
    if g.shape != t.shape or g.ndim != 1 or len(g) < 2:
        raise ValueError("g_grid and tau_grid must be matching 1-D arrays of length >= 2.")

    order = np.argsort(g)
    g_s = g[order]
    t_s = t[order]

    uniq, idx = np.unique(np.round(g_s, 12), return_inverse=True)
    t_u = np.zeros_like(uniq)
    cnt = np.zeros_like(uniq)
    np.add.at(t_u, idx, t_s)
    np.add.at(cnt, idx, 1.0)
    t_u /= np.maximum(cnt, 1.0)

    p = np.clip(np.asarray(pred, dtype=np.float64), float(uniq[0]), float(uniq[-1]))
    return np.asarray(np.interp(p, uniq, t_u), dtype=np.float64)


# ---------------------------------------------------------------------------
# Stateful scikit-learn-style transformer
# ---------------------------------------------------------------------------
class FisherLabelTransformer:
    """Construct, apply, invert, and screen RUL learning targets.

    Parameters
    ----------
    kind:
        One of ``"fisher"``, ``"linear"``, ``"physics"``, ``"pwlinear"``, ``"blend"``.
    family:
        Parametric family name (``"linear"``, ``"power"``, ``"exp"``, ``"stretched"``,
        ``"logistic"``), ``"auto"`` (select by AIC when ``fit(tau, y)`` is called),
        ``"empirical"`` (monotone empirical curve from data), or a custom callable.
    params:
        Parameters for the degradation family (e.g., ``{"beta": 2.72}``).
    sigma2:
        Optional noise variance callable ``sigma2(tau)`` or array on the internal grid.
    include_spread_term:
        Include the Gaussian variance-gradient term in ``I(tau)``.
    rmax_frac:
        Clipping horizon fraction in ``(0, 1]`` for ``kind="pwlinear"``.
    normalize_pwlinear:
        If ``True``, rescale ``pwlinear`` target into ``[0, 1]``.
    lam / gamma:
        Blend weight for ``kind="blend"`` (Eq. 16).
    n_grid:
        Resolution of the internal ``tau`` grid on ``[0, 1]``.
    """

    def __init__(
        self,
        kind: str = "fisher",
        family: str | Callable[..., FloatArray] = "power",
        params: Mapping[str, float] | None = None,
        sigma2: Callable[[FloatArray], FloatArray] | ArrayLike | None = None,
        include_spread_term: bool = False,
        rmax_frac: float = 0.8,
        normalize_pwlinear: bool = False,
        lam: float | None = None,
        gamma: float | None = None,
        n_grid: int = 2000,
    ) -> None:
        valid_kinds = {"fisher", "linear", "physics", "pwlinear", "blend"}
        if kind not in valid_kinds:
            raise ValueError(f"kind must be one of {sorted(valid_kinds)}, got {kind!r}.")
        self.kind = kind
        self.family = family
        self.params = dict(params) if params is not None else {}
        self.sigma2 = sigma2
        self.include_spread_term = include_spread_term
        self.rmax_frac = rmax_frac
        self.normalize_pwlinear = normalize_pwlinear
        self.lam = lam
        self.gamma = gamma
        self.n_grid = int(n_grid)

        self.tau_grid_: FloatArray | None = None
        self.y_grid_: FloatArray | None = None
        self.g_grid_: FloatArray | None = None
        self.fisher_grid_: FloatArray | None = None
        self.fitted_family_: str | None = None
        self.fitted_params_: dict[str, float] | None = None

    def fit(self, tau: ArrayLike | None = None, y: ArrayLike | None = None) -> "FisherLabelTransformer":
        """Build the internal degradation, Fisher information, and label grids."""
        t_grid = np.linspace(0.0, 1.0, self.n_grid)

        if self.family == "auto":
            if tau is None or y is None:
                raise ValueError("tau and y must be provided when family='auto'.")
            best = select_degradation_model(tau, y)[0]
            self.fitted_family_ = best.family
            self.fitted_params_ = dict(best.params)
            func, _ = resolve_degradation_callable(best.family)
            y_grid = np.asarray(func(t_grid, **best.params), dtype=np.float64)
            info = fisher_information(
                best.family,
                t_grid,
                sigma2=self.sigma2,
                include_spread_term=self.include_spread_term,
                **best.params,
            )
        elif self.family == "empirical":
            if tau is None or y is None:
                raise ValueError("tau and y must be provided when family='empirical'.")
            t_grid, y_grid = fit_empirical_curve(tau, y, n_grid=self.n_grid)
            self.fitted_family_ = "empirical"
            self.fitted_params_ = {}
            info = fisher_information(
                y_grid,
                t_grid,
                sigma2=self.sigma2,
                include_spread_term=self.include_spread_term,
            )
        else:
            func, _ = resolve_degradation_callable(self.family)
            self.fitted_family_ = self.family if isinstance(self.family, str) else "custom"
            self.fitted_params_ = dict(self.params)
            y_grid = np.asarray(func(t_grid, **self.params), dtype=np.float64)
            info = fisher_information(
                self.family,
                t_grid,
                sigma2=self.sigma2,
                include_spread_term=self.include_spread_term,
                **self.params,
            )

        if self.kind == "fisher":
            g_grid = optimal_label_from_fisher(info, t_grid)
        elif self.kind == "linear":
            g_grid = y_linear(t_grid)
        elif self.kind == "physics":
            g_grid = y_grid.copy()
        elif self.kind == "pwlinear":
            g_grid = piecewise_linear_label(
                t_grid,
                rmax_frac=self.rmax_frac,
                normalize=self.normalize_pwlinear,
            )
        else:
            g_grid = physics_blend_label(
                y_grid,
                t_grid,
                lam=self.lam,
                gamma=self.gamma,
            )

        self.tau_grid_ = t_grid
        self.y_grid_ = y_grid
        self.g_grid_ = g_grid
        self.fisher_grid_ = info
        return self

    def _require_fitted(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        if (
            self.tau_grid_ is None
            or self.y_grid_ is None
            or self.g_grid_ is None
            or self.fisher_grid_ is None
        ):
            raise RuntimeError("Call .fit() before using FisherLabelTransformer.")
        return self.tau_grid_, self.y_grid_, self.g_grid_, self.fisher_grid_

    def transform(self, tau: ArrayLike) -> FloatArray:
        """Map normalized time ``tau in [0, 1]`` to label values."""
        t_grid, _, g_grid, _ = self._require_fitted()
        t = np.clip(np.asarray(tau, dtype=np.float64), 0.0, 1.0)
        return np.asarray(np.interp(t, t_grid, g_grid), dtype=np.float64)

    def inverse_transform(self, pred: ArrayLike) -> FloatArray:
        """Map label-space predictions back to normalized time ``tau_hat``."""
        t_grid, _, g_grid, _ = self._require_fitted()
        return invert_label(pred, g_grid, t_grid)

    def predict_rul(
        self,
        pred: ArrayLike,
        elapsed: ArrayLike,
        rul_cap: float | None = None,
        tau_floor: float = 0.02,
    ) -> FloatArray:
        """Convert label-space predictions into remaining life ``t * (1 - tau_hat) / tau_hat``."""
        tau_hat = self.inverse_transform(pred)
        th = np.clip(tau_hat, float(tau_floor), 1.0)
        rul = np.asarray(elapsed, dtype=np.float64) * (1.0 - th) / th
        if rul_cap is not None:
            rul = np.clip(rul, 0.0, float(rul_cap))
        return rul

    def screen(self) -> ScreeningResult:
        """Run the pre-training ``CV_{sqrt(I)}`` screen on the fitted trajectory."""
        t_grid, y_grid, _, info = self._require_fitted()
        cv = cv_sqrt_fisher(info, t_grid)
        ratio = 1.0 + cv ** 2
        gap = misspecification_gap(y_grid, label=None, tau=t_grid)
        if cv <= MINIMAL_CV_BOUND:
            regime = "minimal"
            guidance = (
                "Linear target is already near-optimal in the mismatch functional "
                "(CV_sqrt(I) <= 0.173, cost ratio <= 1.03)."
            )
        elif cv <= MODERATE_CV_BOUND:
            regime = "moderate"
            guidance = (
                "Moderate mismatch; a Fisher-aligned or tuned clipped target may help "
                "if per-unit degradation parameters (and noise profile) are accurate."
            )
        else:
            regime = "substantial"
            guidance = (
                "Substantial mismatch (CV_sqrt(I) > 0.500). Screen does not guarantee "
                "accuracy gain without accurate per-unit parameters; calibrate R_max "
                "via Eq. (20) if using a clipped target."
            )
        return ScreeningResult(
            cv_sqrt_i=cv,
            cost_ratio=ratio,
            misspecification_gap=gap,
            regime=regime,
            guidance=guidance,
        )
