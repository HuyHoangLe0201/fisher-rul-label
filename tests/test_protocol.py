from pathlib import Path

import numpy as np
import pytest

import fisher_rul_label as frl

POD_PATH = Path(__file__).resolve().parent.parent / "pod_data.npz"


def test_deployable_hi_and_eol_soh_on_pod_data():
    assert POD_PATH.is_file()
    with np.load(POD_PATH) as d:
        learn_keys = sorted(k for k in d.files if k.startswith("L:"))
        rms_list = [d[k] for k in learn_keys]
        ratio = frl.calibrate_failure_ratio(rms_list)
        assert ratio > 1.0
        hi = frl.deployable_health_indicator(rms_list[0], ratio)
        assert 0.0 <= hi.min() <= hi.max() <= 1.0

        # Battery cell B0005 saturation drops sharply once EoL-anchored (Defect D3)
        caps = d["B:B0005"]
        c_nom = float(caps[0])
        c_eol = 0.80 * c_nom
        soh_clipped = np.clip((caps - c_eol) / (c_nom - c_eol + 1e-8), 0.0, 1.0)
        sat_old = frl.saturation_diagnostic(soh_clipped, split=0.7, win=30)
        soh_anc, meta = frl.eol_anchored_soh(caps, eol_frac=0.80, return_meta=True)
        sat_new = frl.saturation_diagnostic(soh_anc, split=0.7, win=30)
        assert sat_old["frac_zero"] > 0.9
        assert sat_new["frac_zero"] < sat_old["frac_zero"]
        assert meta["n_used"] < meta["n_full"]


def test_no_skill_and_rul_mapping():
    tau = np.linspace(0.7, 1.0, 301)
    ns = frl.no_skill_baselines(tau)
    assert ns["constant_mid"] == pytest.approx(0.3 / np.sqrt(12.0), rel=1e-2)
    rul = frl.rul_from_normalized_time(np.array([0.5, 0.25]), np.array([100.0, 50.0]), rul_cap=125.0)
    assert rul[0] == pytest.approx(100.0)
    assert rul[1] == pytest.approx(125.0)


def test_cmapss_score_asymmetric():
    assert frl.cmapss_asymmetric_score(np.array([10.0]), np.array([10.0])) == pytest.approx(0.0)
    early = frl.cmapss_asymmetric_score(np.array([0.0]), np.array([10.0]))
    late = frl.cmapss_asymmetric_score(np.array([20.0]), np.array([10.0]))
    assert late > early > 0.0


def test_paired_unit_bootstrap():
    se_a = np.full((30, 3), 100.0)  # RMSE = 10
    se_b = np.full((30, 3), 400.0)  # RMSE = 20
    res = frl.paired_unit_bootstrap(se_a, se_b, n_boot=500, seed=1)
    assert res.rmse_first == pytest.approx(10.0)
    assert res.rmse_second == pytest.approx(20.0)
    assert res.gain_pct == pytest.approx(50.0)
    assert res.prob_first_lower == pytest.approx(1.0)
