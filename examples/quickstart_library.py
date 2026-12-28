"""Three-step practitioner workflow from Section 8.1 using fisher-rul-label.

Runs in under 2 seconds using only NumPy and SciPy (no PyTorch or external data required).
"""

from __future__ import annotations

import numpy as np

import fisher_rul_label as frl


def main() -> None:
    print("=== Step 1: Fit degradation family & screen CV_sqrt(I) (Theorem 2, Eq. 14-15) ===")
    tau = np.linspace(0.0, 1.0, 120)
    rng = np.random.default_rng(42)
    y_obs = np.clip(frl.y_power(tau, beta=2.72) + rng.normal(0.0, 0.015, size=len(tau)), 0.0, 1.0)
    y_obs[0], y_obs[-1] = 1.0, 0.0

    ranked = frl.select_degradation_model(tau, y_obs)
    best = ranked[0]
    print(f"Best AIC family: {best.family}  params={best.params}  R2={best.r2:.4f}  w={best.akaike_weight:.3f}")

    screen = frl.screen_label_sensitivity(best.family, **best.params)
    print(
        f"CV_sqrt(I) = {screen.cv_sqrt_i:.3f}, "
        f"J_lin/J_opt = {screen.cost_ratio:.3f}, "
        f"Delta = {screen.misspecification_gap:.4f}, "
        f"regime = {screen.regime}"
    )

    print("\n=== Step 2: Optimal clipping horizon (Eqs. 20-21) ===")
    train_lifetimes = rng.normal(loc=210.0, scale=35.0, size=100).clip(120.0, 340.0)
    test_elapsed = rng.uniform(40.0, 160.0, size=50)
    rul_dist = frl.estimate_labelfree_rul_distribution(train_lifetimes, test_elapsed, samples_per_unit=500)
    eps = 0.095
    r_star = frl.solve_optimal_horizon(eps, rul_dist)
    tau_sol = frl.solve_optimal_horizon_tau(delta=0.095)
    print(f"Cycle-space R_max* (Eq. 20, eps={eps}) = {r_star:.1f} cycles (mean R = {rul_dist.mean():.1f})")
    print(f"Tau-space optimum  (Eq. 21, delta=0.095) -> tau0={tau_sol.tau0:.3f}, rmax_frac={tau_sol.rmax_frac:.3f}")

    print("\n=== Step 3: Build heteroscedastic Fisher-optimal target & invert predictions ===")
    sigma2 = lambda t: frl.sigma2_power_growth(t, sigma0=0.03, c=16.0, p=2.0)
    transformer = frl.FisherLabelTransformer(
        kind="fisher",
        family="power",
        params={"beta": 3.0},
        sigma2=sigma2,
    ).fit()
    tau_eval = np.linspace(0.2, 0.95, 50)
    g_true = transformer.transform(tau_eval)
    pred_noisy = np.clip(g_true + rng.normal(0.0, 0.02, size=len(tau_eval)), 0.0, 1.0)
    metrics = frl.evaluate_label_invariant(
        pred_noisy,
        tau_eval,
        transformer.g_grid_,
        transformer.tau_grid_,
        total_cycles=250.0,
    )
    rul_est = transformer.predict_rul(pred_noisy[:3], elapsed=np.array([50.0, 120.0, 200.0]))
    print(
        f"Label-invariant RMSE_tau = {metrics['rmse_tau']:.4f} "
        f"(beats no-skill={metrics['beats_noskill']}, skill={metrics['skill_score']:.3f})"
    )
    print(f"Sample RUL estimates (cycles) = {np.round(rul_est, 1).tolist()}")


if __name__ == "__main__":
    main()
