# Fisher Information-Guided Label Design for RUL Prediction (`fisher-rul-label`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22069298.svg)](https://doi.org/10.5281/zenodo.22069298)
[![CI](https://github.com/HuyHoangLe0201/fisher-rul-label/actions/workflows/ci.yml/badge.svg)](https://github.com/HuyHoangLe0201/fisher-rul-label/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Reusable Python library (**`fisher-rul-label`**, pure NumPy + SciPy) and complete **Revision 2** reproducibility package for:

> H. H. Le and K.-A. Nguyen, *Fisher Information-Guided Label Design for Remaining Useful
> Life Prediction: Closing the Gap Between Degradation Physics and Learning Targets*,
> Mechanical Systems and Signal Processing (under review, MSSP26-2154, Revision 2).

Archived at <https://doi.org/10.5281/zenodo.22069298> (concept DOI — always resolves to the latest deposited version).

- Every table and figure in Revision 2 is mapped to its producing script and stored result file under `results/` and `figures_r2/`, so each number can be audited without re-running GPU training.
- The reusable `fisher_rul_label` package extracts the theory (Theorems 1–2, Proposition 1, Corollaries 1–3, Eqs. 14–21), degradation model selection, optimal clipping-horizon calibration, and leak-free evaluation protocol into a lightweight, zero-PyTorch library.

## Licence

MIT, see `LICENSE`. The public third-party datasets (C-MAPSS, NASA Ames Battery, PRONOSTIA) are not covered by it and are not redistributed here.

---

## 1. Install and use the `fisher-rul-label` library

Install directly from GitHub (core dependencies are **only** `numpy` and `scipy`):

```bash
pip install git+https://github.com/HuyHoangLe0201/fisher-rul-label.git
```

Or locally in editable mode (with test tools, or full experiment stack):

```bash
pip install -e ".[dev]"           # library + pytest + pandas
pip install -e ".[experiments]"   # full reproduction stack (adds matplotlib, mpmath, torch)
```

### Quickstart (3-step workflow, Section 8.1)

```python
import numpy as np
import fisher_rul_label as frl

# Step 1: Fit candidate degradation models and screen CV_sqrt(I) (Theorem 2, Eqs. 14–15)
tau = np.linspace(0.0, 1.0, 120)
y_obs = frl.y_power(tau, beta=2.72)
best = frl.select_degradation_model(tau, y_obs)[0]
screen = frl.screen_label_sensitivity(best.family, **best.params)
print(screen.cv_sqrt_i, screen.cost_ratio, screen.regime)  # 0.816, 1.666, 'substantial'

# Step 2: Calibrate optimal clipping horizon R_max* (Eq. 20)
r_star = frl.solve_optimal_horizon(eps=0.095, rul_distribution=np.linspace(10, 160, 100))

# Step 3: Build a heteroscedastic Fisher-optimal target and invert predictions to RUL
sigma2 = lambda t: frl.sigma2_power_growth(t, sigma0=0.03, c=16.0, p=2.0)
tf = frl.FisherLabelTransformer(kind="fisher", family="power", params={"beta": 3.0}, sigma2=sigma2).fit()
y_target = tf.transform(tau)
tau_hat = tf.inverse_transform(y_target)
rul_hat = tf.predict_rul(y_target, elapsed=np.full_like(tau, 100.0))
```

Run the self-contained example or CLI:

```bash
python examples/quickstart_library.py
fisher-rul screen --family power --beta 2.72
fisher-rul horizon --eps 0.11 --rul-values 10,25,50,80,110,140
```

### Library modules

| Module | Contents |
|---|---|
| `fisher_rul_label.degradation` | Normalized curves (`y_linear`, `y_power`, `y_exponential`, `y_stretched_exponential`, `y_logistic`), analytical derivatives, multi-start NLS fitting, and AIC/BIC/$n_{\mathrm{eff}}$ selection (`select_degradation_model`, `fit_empirical_curve`). |
| `fisher_rul_label.fisher` | Noise profiles (`sigma2_constant`, `sigma2_power_growth`), Fisher information (`fisher_information`, optional Gaussian spread term), Theorem 1 optimal label (`optimal_label`), Eq. (16) physics blend, Theorem 2 exact `cv_sqrt_fisher` / `cost_ratio` + closed forms, `screen_label_sensitivity`, monotone `invert_label`, and `FisherLabelTransformer`. |
| `fisher_rul_label.horizon` | Two-region prediction risk (`two_region_risk`, Eq. 19), coverage floor, `estimate_model_quality_eps`, cycle-space solver (`solve_optimal_horizon`, Eq. 20), tau-space closed form (`solve_optimal_horizon_tau`, Eq. 21), `estimate_labelfree_rul_distribution`, and held-out validation calibrator (`calibrate_horizon_from_validation`). |
| `fisher_rul_label.protocol` | Leak-free bearing HI (`calibrate_failure_ratio`, `deployable_health_indicator`), EoL-anchored battery SoH (`eol_anchored_soh`, `saturation_diagnostic`), `no_skill_baselines`, `evaluate_label_invariant`, `rul_from_normalized_time`, `cmapss_asymmetric_score`, and `paired_unit_bootstrap`. |
| `fisher_rul_label.cli` | `fisher-rul` command-line tool (`screen`, `horizon`). |

---

## 2. Reproducing the paper (Revision 2 / v2.0.0)

### One-command audit (no raw datasets needed)

```bash
python reproduce.py --mode audit
```

Verifies every stored Revision 2 result file under `results/`, `figures_r2/fig2.pdf`–`fig10.pdf`, Table 2 closed forms, Table 5 (`v31` reproduces `v17`), Table 6/7/8 summaries, Section 7.3 held-out horizons (`v34`), Table 11 EoL-anchored battery fits (`e9`), bootstrap intervals (`v35`), and `pod_data.npz`.

Run the unit and reproducibility test suite:

```bash
python -m pytest -q
```

### Repository contents

| Path | Description |
|---|---|
| `fisher_rul_label/` | Installable NumPy/SciPy library and `fisher-rul` CLI |
| `examples/` | Standalone practitioner quickstart script |
| `tests/` | Unit, mathematical-identity, protocol, and stored-result tests (no raw data needed) |
| `reproduce.py` | Single entrypoint for `--mode audit`, `--mode figures`, and `--mode rerun-analysis` |
| `*.py` (root) | Experiment harness: shared library, protocol, and one script per experiment |
| `results/` | Every result file the paper draws on — CSV summaries, per-run records, run logs |
| `figures_r2/` | Figures as they appear in Revision 2 of the paper (`fig2.pdf`–`fig10.pdf`) |
| `figures/` | Figures as they appeared in Revision 1 |
| `pod_data.npz` | 0.19 MB derived export: bearing RMS health indicators and cell discharge capacities |

### Which script produces which table or figure

Numbering follows Revision 2 of the paper. The docstrings of scripts written for an earlier version keep the numbering of that version.

| Paper | Script | Result file |
|---|---|---|
| Table 1 | descriptive: the approaches to the training target, and where the paper evaluates each | — |
| Table 2 | analytic — quadrature of the closed form in Section 4 (`fisher_rul_label.cost_ratio_powerlaw`) | — |
| Table 3 | analytic, except the battery row | `results/e9_eol_anchored_fits.csv` |
| Table 4 | the training configuration used throughout | — |
| Table 5 | `v17_synthetic.py`; target (d), built from the full Fisher information, and the error of each held-out trajectory, `v31_full_fisher.py` | `results/v17_runs.csv`, `results/v31_runs.csv`, `results/v31_units.csv` |
| Table 6 | `v16_rmax.py`; the column without a horizon, `v16b_uncapped.py` | `results/v16_FD00*_summary.csv`, `results/v16b_FD00*_uncapped_runs.csv` |
| Table 7 | `v18_cmapss_archs.py` | `results/v18_FD001_runs.csv` |
| Table 8 | `v26_sota_cmapss.py` (DCNN, DAST and the Dual-Mixer), `v27_label_methods.py` (LSTM), `v29_sota_analysis.py` | `results/v26/*/v26_runs.csv`, `results/v27_FD00*_runs.csv`, `results/v29.log` |
| Table 9 | `v3_challenge.py`, `v7_blend.py`, `v8_blend_fleet.py` | `results/v_final_all_protocols.csv` |
| Table 10 | `v21_residual_profile.py` | `results/v21.log`, `results/v21_residuals.csv` |
| Table 11 | `e9_eol_anchored_fits.py` | `results/e9_eol_anchored_fits.csv` |
| Figure 1 | drawn in TikZ in the manuscript source | — |
| Figures 2–10 | `v28_figures_r2.py` | `figures_r2/fig2.pdf` … `fig10.pdf` |
| Section 7.3, the horizon of equation (20) calibrated at R_max = 90 alone | `v29_sota_analysis.py` (the LSTM rows, "from 90 alone") | `results/v29.log` |
| Section 7.4, architectures designed for C-MAPSS | `v26_sota_cmapss.py`, `v29_sota_analysis.py` | `results/v26/`, `results/v29.log` |
| Sections 7.3 and 7.4, the horizon of equation (20) with the remaining-life distribution estimated from the training lifetimes | `v30_horizon_labelfree.py` | `results/v30.log`, `results/v30_horizon_labelfree.csv` |
| Section 7.3, epsilon measured on training engines held out from training, and the LSTM at the horizons it sets | `v33_val_epsilon.py` (run as private Kaggle CPU notebooks), `v34_horizon_validation.py`, `v32_cmapss_predictions.py` | `results/v33/*/`, `results/v34_preregistration.txt`, `results/v34.log`, `results/v34_horizons.csv`, `results/v34_eps.csv`, `results/v32_FD00*_runs.csv` |
| Sections 7.2–7.4, intervals from resampling the held-out trajectories and the test engines | `v32_cmapss_predictions.py`, `v35_unit_bootstrap.py` | `results/v32_FD00*_predictions.csv`, `results/v31_units.csv`, `results/v35_bootstrap.csv` |
| Section 7.5, the three protocol defects | `e1_battery_recal.py`, `protocol_v2.py` | `results/e1_battery_saturation_diagnostic.csv` |
| Section 7.8, degradation model selection | `e8_model_selection.py`, `e9_eol_anchored_fits.py` | `results/e8_fits.csv`, `results/e8_fit.log` |
| Section 7.5, defect (i): failure-threshold sensitivity | `e7_threshold.py` | `results/e7_battery.log` |

`protocol_v2.py` implements the evaluation protocol of Sections 7.1 and 7.5: `eol_anchored_soh` for the end-of-life-anchored battery window, `deployable_hi` for the leak-free bearing health indicator, and `saturation_report` for the saturation diagnostic.

### Running experiment scripts

```bash
pip install -r requirements.txt
python e9_eol_anchored_fits.py
```

Scripts that only re-derive quantities from the files in `results/` — including `e9_eol_anchored_fits.py`, `v29_sota_analysis.py`, and the figure script `v28_figures_r2.py` — run without GPU training. Scripts that retrain models need the public datasets.

`v26_sota_cmapss.py` needs PyTorch and, in practice, a GPU. Its `--data` and `--out` arguments default to the Kaggle layout (`/kaggle/input`, `/kaggle/working`): the recorded runs were made as private Kaggle notebooks, and each folder of `results/v26/` holds one notebook's output and log. The paper uses model `dcnn` (DCNN as its paper states it), model `dastc` (DAST as its authors' public code has it), and model `dmix` (the Dual-Mixer of Fu et al. 2024 as its authors' training script has it, without the supervised contrastive loss), from the sweep notebooks and the `plan` notebooks, which run each architecture at the horizon equation (20) predicts for it (`--plan`). Also kept: model `dast`, DAST as the text of its paper describes it, which `dastc` replaced because it reproduces the published errors more closely, and of which Section 7.4 uses only the runs at R_max = 125; model `dmix_text`, the Dual-Mixer as the text of its paper configures it, run at R_max = 125 only (in `results/v26/mssp-r2-dmix-pilot/`) and compared in Section 7.4 under the score of that paper (column `rmse_paper`); `results/v26/pilot/`, a first check of the implementation at the conventional horizon; and `results/v26_checks/`, the runs that compared the DAST variants (`dast_norm`, `dast_nodrop`, `dast_rows`), tried DCNN with its target divided by the horizon (`dcnn_norm`), and reran the DCNN seed that failed on FD004. `v29_sota_analysis.py` reads only `results/v26/`, and reports the checks separately.

Where `dastc` and `dmix` depart from the text of their papers (Section 7.4 refers here for these details; the header of `v26_sota_cmapss.py` and its `DAST_VARIANTS` give the same): DAST's public code (`github.com/Zzzsdu/DAST`) applies no dropout, no mask in the decoder, and no positional encoding on the decoder input, ends in an ELU and one linear layer, divides the target by its cap, appends the window mean and slope of each sensor as two further rows of the window rather than as channels, and stretches a test engine shorter than the window to the window's length by a cubic spline; `dastc` takes all of these, and `dast` follows the text. The Dual-Mixer's training script holds out a fifth of the training engines for early stopping with a patience of five epochs, and trains with Adam at a learning rate of `1e-3`, batch size `1024`, and at most `100` epochs on the target `(min(R, R_max) + 1) / (R_max + 1)`; `dmix` follows the script, and `dmix_text` the paper's text (`lr=1e-2`, batch size `128`, `100` epochs, no engines held out).

`v30_horizon_labelfree.py` trains nothing: it solves equation (20) from `results/v29_summary.csv`, once with the remaining-life distribution of the test engines (the held-out official RUL) and once with that distribution estimated from the training lifetimes conditioned on each test engine's elapsed cycles. It reads the C-MAPSS files, so it needs `MSSP_DATA_ROOT`.

`v31_full_fisher.py` repeats the simulation of `v17_synthetic.py` with a fourth target built from the full Fisher information of the observation (level and spread terms) and records the error of every held-out trajectory (`results/v31_units.csv`); its targets (a)–(c) reproduce `results/v17_runs.csv` exactly.

`v32_cmapss_predictions.py` repeats runs of `v16_rmax.py` and `v27_label_methods.py` at chosen horizons, records each test engine's prediction, and prints the difference from the run it repeats (zero for every run the paper uses); it also trains the LSTM at the horizons `v34_horizon_validation.py` sets. `v33_val_epsilon.py` holds out a fifth of the training engines per seed and trains the LSTM on the rest at each calibration horizon (eight private Kaggle CPU notebooks under `results/v33/`). `v34_horizon_validation.py` and `v35_unit_bootstrap.py` train nothing: the first solves equation (20) with epsilon from the held-out engines by the pre-registered rule in `results/v34_preregistration.txt`, and the second computes the paired unit-bootstrap intervals of Sections 7.2–7.4.

### Datasets

Set `MSSP_DATA_ROOT` to a directory laid out as below. None of the datasets are redistributed here.

```text
$MSSP_DATA_ROOT/
├── CMAPSSData/                                    train_FD00*.txt, test_FD00*.txt, RUL_FD00*.txt
├── NASABattery/                                   B0005.mat, B0006.mat, B0007.mat, B0018.mat
└── phm-ieee-2012-data-challenge-dataset-master/
    ├── Learning_set/
    ├── Test_set/
    └── Full_Test_Set/
```

* C-MAPSS turbofan and NASA Ames Battery datasets: NASA Prognostics Data Repository,
  <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
* PRONOSTIA bearings: IEEE PHM 2012 Prognostic Data Challenge.

```bash
export MSSP_DATA_ROOT=/path/to/data        # Windows: set MSSP_DATA_ROOT=D:\path\to\data
```

Without the raw archives, `import pod_shim` before `fisher_lab` redirects the bearing and battery loaders to `pod_data.npz`, which carries the derived series the experiments consume.

### Reproducibility notes

* Three seeds (`42`, `7`, `13`) per configuration; tables report the mean, and `results/*_runs.csv` keeps the per-seed records.
* Training runs need a GPU to finish in reasonable time; the recorded C-MAPSS SOTA runs took roughly 25 GPU hours in total.
* `_cache/` is regenerated on demand and is not tracked.

---

## 3. Citation

```bibtex
@article{le2026fisher_rul_label,
  author  = {Le, Huy Hoang and Nguyen, Kim-Anh},
  title   = {Fisher Information-Guided Label Design for Remaining Useful Life Prediction:
             Closing the Gap Between Degradation Physics and Learning Targets},
  journal = {Mechanical Systems and Signal Processing},
  year    = {2026},
  note    = {Manuscript MSSP26-2154 (Revision 2)}
}

@software{le2026fisher_rul_label_code,
  author    = {Le, Huy Hoang and Nguyen, Kim-Anh},
  title     = {fisher-rul-label and Experiment Harness for: Fisher Information-Guided
               Label Design for Remaining Useful Life Prediction},
  year      = {2026},
  version   = {2.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22069298},
  url       = {https://doi.org/10.5281/zenodo.22069298}
}
```
