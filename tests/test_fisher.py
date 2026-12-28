import numpy as np
import pytest

import fisher_rul_label as frl


def test_proposition_1_powerlaw_gap():
    tau = np.linspace(0.0, 1.0, 20000)
    assert frl.delta_powerlaw(1.0) == pytest.approx(0.0, abs=1e-12)
    for beta in (1.5, 2.72, 3.0, 6.0):
        num = frl.misspecification_gap("power", tau=tau, beta=beta)
        ana = frl.delta_powerlaw(beta)
        assert num == pytest.approx(ana, abs=1e-6)


def test_corollary_1_and_2_constant_noise():
    tau = np.linspace(0.0, 1.0, 4000)
    # Corollary 1: g* == y* under constant noise
    for beta in (1.5, 3.0, 6.0):
        g_star = frl.optimal_label("power", tau, beta=beta)
        y_star = frl.y_power(tau, beta=beta)
        assert np.max(np.abs(g_star - y_star)) < 1e-5
    # Corollary 2: linear is a fixed point
    g_lin = frl.optimal_label("linear", tau)
    assert np.max(np.abs(g_lin - (1.0 - tau))) < 1e-10


def test_corollary_3_heteroscedastic_separation():
    # Paper Section 5.3: power-law beta=3, sigma^2 = sigma0^2(1 + c*tau^2)
    # ||g* - y*||_2 = 0, 0.047, 0.071, 0.087 at c = 0, 4, 16, 64
    tau = np.linspace(0.0, 1.0, 4000)
    y_star = frl.y_power(tau, beta=3.0)
    for c, expected in [(0.0, 0.0), (4.0, 0.047), (16.0, 0.071), (64.0, 0.087)]:
        s2 = lambda t, _c=c: frl.sigma2_power_growth(t, sigma0=1.0, c=_c, p=2.0)
        g_star = frl.optimal_label("power", tau, sigma2=s2, beta=3.0)
        l2_sep = float(np.sqrt(np.mean((g_star - y_star) ** 2)))
        assert l2_sep == pytest.approx(expected, abs=0.002)


def test_theorem_1_minimizes_J_functional():
    tau = np.linspace(0.0, 1.0, 2000)
    s2 = lambda t: frl.sigma2_power_growth(t, sigma0=1.0, c=16.0, p=2.0)
    info = frl.fisher_information("power", tau, sigma2=s2, beta=3.0)
    g_opt = frl.optimal_label_from_fisher(info, tau)
    j_opt = frl.mismatch_functional(g_opt, info, tau)
    j_lin = frl.mismatch_functional(1.0 - tau, info, tau)
    j_phys = frl.mismatch_functional(frl.y_power(tau, beta=3.0), info, tau)
    assert j_opt < j_lin
    assert j_opt < j_phys


def test_theorem_2_exact_cost_ratio_closed_forms():
    tau = np.linspace(0.0, 1.0, 20000)
    for beta in (1.5, 2.41, 2.66, 2.72, 2.82, 6.0):
        info = frl.fisher_information("power", tau, beta=beta)
        assert frl.cv_sqrt_fisher(info, tau) == pytest.approx(frl.cv_sqrt_powerlaw(beta), rel=1e-4)
        assert frl.cost_ratio(info, tau) == pytest.approx(frl.cost_ratio_powerlaw(beta), rel=1e-4)

    for alpha in (1.0, 2.5, 4.0):
        info = frl.fisher_information("exp", tau, alpha=alpha)
        assert frl.cost_ratio(info, tau) == pytest.approx(frl.cost_ratio_exponential(alpha), rel=1e-4)

    # Table 2 spot check: IGBT alpha=2.5 -> CV=0.688, ratio=1.474
    info_igbt = frl.fisher_information("exp", tau, alpha=2.5)
    assert frl.cv_sqrt_fisher(info_igbt, tau) == pytest.approx(0.688, abs=0.002)
    assert frl.cost_ratio(info_igbt, tau) == pytest.approx(1.474, abs=0.002)


def test_pinn_blend_convergence_eq16():
    # Section 6.1: ||g_lambda - g*|| at beta=6 decreases as 0.400, 0.364, 0.200, 0.036, 0.004
    tau = np.linspace(0.0, 1.0, 4000)
    g_star = frl.optimal_label("power", tau, beta=6.0)
    expected = [(0.0, 0.400), (0.1, 0.364), (1.0, 0.200), (10.0, 0.036), (100.0, 0.004)]
    for lam, exp_d in expected:
        g_lam = frl.physics_blend_label("power", tau, lam=lam, beta=6.0)
        dist = float(np.sqrt(np.mean((g_lam - g_star) ** 2)))
        assert dist == pytest.approx(exp_d, abs=0.005)


def test_screening_regimes():
    assert frl.screen_label_sensitivity("power", beta=1.05).regime == "minimal"
    assert frl.screen_label_sensitivity("power", beta=1.5).regime == "moderate"
    assert frl.screen_label_sensitivity("power", beta=2.72).regime == "substantial"


def test_transformer_roundtrip_and_auto_fit():
    tau = np.linspace(0.0, 1.0, 100)
    y = frl.y_power(tau, beta=2.72)
    tf = frl.FisherLabelTransformer(kind="fisher", family="auto", n_grid=1000).fit(tau, y)
    assert tf.fitted_family_ == "power"
    assert tf.fitted_params_["beta"] == pytest.approx(2.72, rel=1e-2)

    g = tf.transform(tau)
    tau_rec = tf.inverse_transform(g)
    assert np.max(np.abs(tau_rec - tau)) < 2e-3

    rul = tf.predict_rul(tf.transform(0.5), elapsed=100.0)
    assert rul == pytest.approx(100.0, rel=1e-2)


def test_invert_label_flat_region_midpoint():
    tau = np.linspace(0.0, 1.0, 1001)
    g = frl.piecewise_linear_label(tau, rmax_frac=0.6)
    # Flat stretch is tau in [0.0, 0.4] where g == 0.6 -> centroid is 0.2
    tau_hat = frl.invert_label(np.array([0.6]), g, tau)
    assert tau_hat[0] == pytest.approx(0.2, abs=1e-3)
