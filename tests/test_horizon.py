import math

import numpy as np
import pytest

import fisher_rul_label as frl


def test_solve_optimal_horizon_eq20_exact():
    dist = np.array([20.0, 50.0, 90.0, 120.0, 180.0, 220.0])
    eps = 0.12
    r_star = frl.solve_optimal_horizon(eps, dist)
    lhs = (eps ** 2) * r_star
    rhs = float(np.mean(np.maximum(dist - r_star, 0.0)))
    assert lhs == pytest.approx(rhs, abs=1e-8)

    # Zero noise returns max(R)
    assert frl.solve_optimal_horizon(0.0, dist) == pytest.approx(220.0)


def test_solve_optimal_horizon_tau_eq21():
    delta = 0.1
    res = frl.solve_optimal_horizon_tau(delta)
    expected_ratio = 2.0 * math.sqrt(3.0) * delta
    assert (res.tau0 / (1.0 - res.tau0)) == pytest.approx(expected_ratio, rel=1e-10)
    assert res.rmax_frac == pytest.approx(1.0 - res.tau0, rel=1e-12)

    # Verify it beats nearby perturbations
    for shift in (-0.05, 0.05):
        t = np.clip(res.tau0 + shift, 1e-4, 1.0 - 1e-4)
        risk = (t ** 3) / 12.0 + (delta ** 2) * ((1.0 - t) ** 3)
        assert risk > res.min_risk


def test_two_region_risk_linear_vs_flat():
    tau = np.linspace(0.0, 1.0, 2001)
    # Linear label has |g'| = 1 > sigma_eps = 0.05 everywhere
    r_lin = frl.two_region_risk(1.0 - tau, tau, sigma_eps=0.05)
    assert r_lin.unresolvable_mass == pytest.approx(0.0, abs=1e-12)
    assert r_lin.resolved_risk == pytest.approx(0.05 ** 2, rel=1e-3)

    # Clipped label flat on [0, 0.4]
    g_clip = frl.piecewise_linear_label(tau, rmax_frac=0.6)
    r_clip = frl.two_region_risk(g_clip, tau, sigma_eps=0.05)
    assert r_clip.unresolvable_mass == pytest.approx(0.4, abs=5e-3)
    assert r_clip.centroid == pytest.approx(0.2, abs=5e-3)
    # Exact unresolvable risk: int_0^0.4 (t - 0.2)^2 dt = 0.4^3 / 12
    assert r_clip.unresolvable_risk == pytest.approx((0.4 ** 3) / 12.0, abs=1e-3)


def test_labelfree_distribution_positive():
    train_life = np.array([150.0, 180.0, 210.0, 250.0])
    test_seen = np.array([50.0, 120.0, 300.0])  # last exceeds all training lifetimes -> fallback 1.0
    dist = frl.estimate_labelfree_rul_distribution(train_life, test_seen, samples_per_unit=200)
    assert len(dist) == 600
    assert np.all(dist >= 1.0)


def test_calibrate_horizon_from_validation_modes():
    rng = np.random.default_rng(7)
    target_dist = np.array([30, 60, 90, 120, 150, 180], dtype=float)
    val_records = []
    for seed in (42, 7):
        for h in (90.0, 125.0):
            rul = np.tile(np.arange(0, 200, 10, dtype=float), 5)
            pred = np.minimum(rul, h) + rng.normal(0.0, 0.1 * h, size=len(rul))
            val_records.append({"seed": seed, "rmax": h, "rul": rul, "pred": pred})

    for mode in ("matched", "every", "subcap"):
        res = frl.calibrate_horizon_from_validation(val_records, target_dist, mode=mode)
        assert res.mode == mode
        assert res.lo <= res.r_max_star <= res.hi
        assert res.r_max_star > 0
