from pathlib import Path
import subprocess
import sys

import pandas as pd

import fisher_rul_label.cli as cli

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def test_pure_numpy_scipy_no_torch_import():
    code = "import sys, fisher_rul_label as f; assert 'torch' not in sys.modules; assert 'pandas' not in sys.modules; print(f.__version__)"
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out == "2.0.0"


def test_cli_smoke(capsys):
    rc = cli.main(["screen", "--family", "power", "--beta", "2.72"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "0.816" in captured
    assert "substantial" in captured

    rc2 = cli.main(["horizon", "--eps", "0.12", "--rul-values", "20,50,90,120,180,220"])
    assert rc2 == 0
    captured2 = capsys.readouterr().out
    assert "R_max*" in captured2


def test_stored_round2_results_integrity():
    v17 = pd.read_csv(RES / "v17_runs.csv").set_index(["c", "label", "seed"])["rmse_tau"]
    v31 = pd.read_csv(RES / "v31_runs.csv").set_index(["c", "label", "seed"])["rmse_tau"]
    common = v17.index.intersection(v31.index)
    assert len(common) == 36
    assert float((v31.loc[common] - v17.loc[common]).abs().max()) < 1e-12

    e9 = pd.read_csv(RES / "e9_eol_anchored_fits.csv")
    assert list(e9["cell"]) == ["B0005", "B0006", "B0007", "B0018"]

    v34 = pd.read_csv(RES / "v34_horizons.csv")
    prim = v34[v34["eps_from"] == "matched"]
    assert len(prim) == 4
    # Manuscript Conclusions: trained LSTM at v34 matched midpoints is within 0.4% of best swept
    for _, row in prim.iterrows():
        v32 = pd.read_csv(RES / f"v32_{row.fd}_runs.csv")
        sub = v32[v32["rmax"] == row.mid]
        assert len(sub) == 3
        pct_gap = 100.0 * (float(sub["rmse_cycles"].mean()) / float(row.best) - 1.0)
        assert pct_gap < 0.4

    for k in range(2, 11):
        assert (ROOT / "figures_r2" / f"fig{k}.pdf").is_file()
