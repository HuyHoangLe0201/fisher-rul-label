import numpy as np
import pytest

import fisher_rul_label as frl


def test_boundary_conditions_all_families():
    tau = np.linspace(0.0, 1.0, 200)
    cases = [
        ("linear", {}),
        ("power", {"beta": 2.72}),
        ("power", {"beta": 0.7}),
        ("exp", {"alpha": 2.5}),
        ("exp", {"alpha": 1e-10}),
        ("stretched", {"alpha_b": 1.353, "b": 2.243}),
        ("stretched", {"alpha_b": 1e-10, "b": 1.5}),
        ("logistic", {"k": 5.0, "t0": 0.68}),
    ]
    for fam, params in cases:
        vals = frl.evaluate_model(fam, tau, params)
        assert vals[0] == pytest.approx(1.0, abs=1e-12)
        assert vals[-1] == pytest.approx(0.0, abs=1e-12)
        assert np.all(np.diff(vals) <= 1e-10)


def test_smooth_limits():
    tau = np.linspace(0.0, 1.0, 50)
    assert np.allclose(frl.y_exponential(tau, 1e-10), frl.y_linear(tau), atol=1e-8)
    assert np.allclose(frl.y_stretched_exponential(tau, 1e-10, 2.2), frl.y_power(tau, 2.2), atol=1e-8)


def test_analytical_derivatives_match_finite_diff():
    tau = np.linspace(0.05, 0.95, 100)
    eps = 1e-6
    for fam, params in [
        ("linear", {}),
        ("power", {"beta": 3.0}),
        ("exp", {"alpha": 2.5}),
        ("stretched", {"alpha_b": 1.353, "b": 2.243}),
        ("logistic", {"k": 6.0, "t0": 0.6}),
    ]:
        func, deriv = frl.resolve_degradation_callable(fam)
        assert deriv is not None
        num = (func(tau + eps, **params) - func(tau - eps, **params)) / (2.0 * eps)
        ana = deriv(tau, **params)
        assert np.allclose(ana, num, rtol=1e-5, atol=1e-6)


def test_model_selection_recovers_power_law():
    tau = np.linspace(0.0, 1.0, 150)
    y = frl.y_power(tau, beta=3.2)
    ranked = frl.select_degradation_model(tau, y)
    assert len(ranked) == 5
    assert sum(r.akaike_weight for r in ranked) == pytest.approx(1.0, abs=1e-9)
    fit_pow = next(r for r in ranked if r.family == "power")
    assert fit_pow.params["beta"] == pytest.approx(3.2, rel=1e-3)
    assert fit_pow.r2 > 0.999999
    assert ranked[0].family == "power"


def test_fit_empirical_curve_monotone_endpoints():
    tau = np.linspace(0.0, 1.0, 80)
    rng = np.random.default_rng(0)
    y_noisy = frl.y_power(tau, beta=2.5) + rng.normal(0.0, 0.02, size=len(tau))
    tg, yg = frl.fit_empirical_curve(tau, y_noisy, n_grid=200, smooth_window=11)
    assert tg.shape == (200,)
    assert yg[0] == pytest.approx(1.0, abs=1e-12)
    assert yg[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(yg) <= 1e-12)
