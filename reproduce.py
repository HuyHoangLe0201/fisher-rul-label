"""Single-command audit and reproduction entrypoint for MSSP26-2154 (Revision 2).

Usage:
    python reproduce.py                  # default: --mode audit (no external data required)
    python reproduce.py --mode audit     # verify stored Round 2 CSVs, key numbers, and figures_r2/
    python reproduce.py --mode figures   # regenerate figures_r2/fig2.pdf..fig10.pdf via v28_figures_r2.py
    python reproduce.py --mode rerun-analysis  # re-run non-training analysis scripts (needs MSSP_DATA_ROOT)
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fisher_rul_label as frl

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG_R2 = ROOT / "figures_r2"


def _check_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def run_audit() -> int:
    print("=== MSSP26-2154 Revision 2 Audit ===")
    required_results = [
        "e9_eol_anchored_fits.csv",
        "v17_runs.csv",
        "v31_runs.csv",
        "v31_units.csv",
        "v16_FD001_summary.csv",
        "v16_FD002_summary.csv",
        "v16_FD003_summary.csv",
        "v16_FD004_summary.csv",
        "v16b_FD001_uncapped_runs.csv",
        "v16b_FD004_uncapped_runs.csv",
        "v18_FD001_runs.csv",
        "v29_summary.csv",
        "v29_horizons.csv",
        "v30_horizon_labelfree.csv",
        "v34_horizons.csv",
        "v34_eps.csv",
        "v34_preregistration.txt",
        "v35_bootstrap.csv",
        "v_final_all_protocols.csv",
        "e1_battery_saturation_diagnostic.csv",
        "e8_fits.csv",
    ]
    for name in required_results:
        _check_file(RES / name, "result file")
    print(f"[OK] {len(required_results)} core Round 2 result files present in results/")

    # Check figures_r2/fig2.pdf .. fig10.pdf
    fig_names = [f"fig{k}.pdf" for k in range(2, 11)]
    for name in fig_names:
        _check_file(FIG_R2 / name, "Revision 2 figure")
    print(f"[OK] All {len(fig_names)} Revision 2 data figures present in figures_r2/")

    # Table 2: exact CV_sqrt(I) and cost ratio closed forms
    for label, beta, exp_cv, exp_ratio in [
        ("FD001", 2.72, 0.816, 1.666),
        ("FD002", 2.41, 0.721, 1.520),
        ("FD003", 2.82, 0.845, 1.714),
        ("FD004", 2.66, 0.799, 1.638),
    ]:
        cv = frl.cv_sqrt_powerlaw(beta)
        cr = frl.cost_ratio_powerlaw(beta)
        assert abs(cv - exp_cv) < 0.002, f"{label} CV mismatch: {cv} vs {exp_cv}"
        assert abs(cr - exp_ratio) < 0.002, f"{label} ratio mismatch: {cr} vs {exp_ratio}"
    print("[OK] Table 2 analytical CV_sqrt(I) and cost ratios verified")

    # Table 5: v31 reproduces v17
    v17 = pd.read_csv(RES / "v17_runs.csv").set_index(["c", "label", "seed"])["rmse_tau"]
    v31 = pd.read_csv(RES / "v31_runs.csv").set_index(["c", "label", "seed"])["rmse_tau"]
    common = v17.index.intersection(v31.index)
    max_diff = float((v31.loc[common] - v17.loc[common]).abs().max())
    assert len(common) == 36 and max_diff < 1e-12, f"v31 vs v17 drift: n={len(common)}, max={max_diff}"
    print(f"[OK] Table 5: v31 reproduces all {len(common)} common v17 runs (max diff = {max_diff:.2e})")

    # Table 6: C-MAPSS LSTM sweep + uncapped column
    f1 = pd.read_csv(RES / "v16_FD001_summary.csv").set_index("rmax")
    f1_u = pd.read_csv(RES / "v16b_FD001_uncapped_runs.csv")["rmse_cycles"].mean()
    f4_u = pd.read_csv(RES / "v16b_FD004_uncapped_runs.csv")["rmse_cycles"].mean()
    print(
        f"[OK] Table 6: FD001 RMSE@125={f1.loc[125.0, 'rmse']:.2f}, "
        f"RMSE@250={f1.loc[250.0, 'rmse']:.2f}, uncapped={f1_u:.2f}; "
        f"FD004 uncapped={f4_u:.2f}"
    )

    # Table 7: 4 architectures on FD001
    v18 = pd.read_csv(RES / "v18_FD001_runs.csv")
    arch_means = v18[v18["rmax"] == 125.0].groupby("arch")["rmse_cycles"].mean()
    arch_span = float(arch_means.max() - arch_means.min())
    print(f"[OK] Table 7: FD001 archs={dict(arch_means.round(2))}, span={arch_span:.2f} cycles")

    # Table 8: v29_summary architecture counts
    v29 = pd.read_csv(RES / "v29_summary.csv")
    models = sorted(v29["model"].unique().tolist())
    assert {"lstm", "dcnn", "dastc", "dmix"}.issubset(set(models))
    print(f"[OK] Table 8: v29_summary contains {len(v29)} rows across models {models}")

    # Section 7.3: v34 held-out validation horizons (compared against trained LSTM in v32)
    v34 = pd.read_csv(RES / "v34_horizons.csv")
    prim = v34[v34["eps_from"] == "matched"][["fd", "lo", "hi", "mid", "best"]]
    assert len(prim) == 4
    trained_gaps = {}
    for _, row in prim.iterrows():
        v32 = pd.read_csv(RES / f"v32_{row.fd}_runs.csv")
        sub = v32[v32["rmax"] == row.mid]
        assert len(sub) == 3
        trained_gaps[row.fd] = 100.0 * (float(sub["rmse_cycles"].mean()) / float(row.best) - 1.0)
    max_gap_pct = max(trained_gaps.values())
    assert max_gap_pct < 0.4
    print(
        f"[OK] Section 7.3: v34 matched midpoints={dict(zip(prim['fd'], prim['mid']))}, "
        f"max trained LSTM gap vs best={max_gap_pct:+.2f}%"
    )

    # Table 11: EoL-anchored battery fits
    e9 = pd.read_csv(RES / "e9_eol_anchored_fits.csv")
    assert list(e9["cell"]) == ["B0005", "B0006", "B0007", "B0018"]
    b_lo, b_hi = float(e9["b_eol"].min()), float(e9["b_eol"].max())
    cv_lo, cv_hi = float(e9["cv_stretched_eol"].min()), float(e9["cv_stretched_eol"].max())
    print(f"[OK] Table 11: NASA EoL-anchored b=[{b_lo:.3f}, {b_hi:.3f}], CV_sqrt(I)=[{cv_lo:.3f}, {cv_hi:.3f}]")

    # Check bootstrap output
    v35 = pd.read_csv(RES / "v35_bootstrap.csv")
    row_fd1 = v35[(v35["kind"] == "cmapss") & (v35["where"] == "FD001") & (v35["first"] == "125") & (v35["second"] == "250")]
    assert len(row_fd1) == 1
    diff_fd1 = float(row_fd1["diff"].iloc[0])
    assert math.isclose(abs(diff_fd1), 11.20843, rel_tol=1e-3)
    print(f"[OK] Bootstrap: FD001 125 vs 250 diff = {diff_fd1:+.2f} cycles ({int(row_fd1['B'].iloc[0])} resamples)")

    # Check pod_data.npz integrity
    pod_path = ROOT / "pod_data.npz"
    _check_file(pod_path, "derived export pod_data.npz")
    with np.load(pod_path) as pod:
        keys = list(pod.files)
    n_batt = sum(1 for k in keys if k.startswith("B:"))
    n_learn = sum(1 for k in keys if k.startswith("L:"))
    n_full = sum(1 for k in keys if k.startswith("F:"))
    print(f"[OK] pod_data.npz readable ({n_learn} Learning bearings, {n_full} Full_Test bearings, {n_batt} battery cells)")

    print("\nALL AUDITS PASSED.")
    return 0


def run_figures() -> int:
    cmd = [sys.executable, str(ROOT / "v28_figures_r2.py")]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


def run_analysis() -> int:
    env = os.environ.copy()
    if "MSSP_DATA_ROOT" not in env:
        print("Warning: MSSP_DATA_ROOT is not set; scripts requiring C-MAPSS will look under ./data/")
    scripts = [
        ("e9_eol_anchored_fits.py", []),
        ("v29_sota_analysis.py", []),
        ("v30_horizon_labelfree.py", []),
        ("v34_horizon_validation.py", []),
        ("v35_unit_bootstrap.py", []),
    ]
    for script, extra in scripts:
        cmd = [sys.executable, str(ROOT / script), *extra]
        print(f"\n--- Running {script} ---")
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        if rc != 0:
            print(f"Failed: {script} exited with code {rc}", file=sys.stderr)
            return rc
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit or reproduce MSSP26-2154 Revision 2 results.")
    parser.add_argument(
        "--mode",
        choices=("audit", "figures", "rerun-analysis"),
        default="audit",
        help="audit (default, no raw data needed), figures, or rerun-analysis.",
    )
    args = parser.parse_args()
    if args.mode == "audit":
        return run_audit()
    if args.mode == "figures":
        return run_figures()
    return run_analysis()


if __name__ == "__main__":
    raise SystemExit(main())
