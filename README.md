# Fisher Information-Guided Label Design for RUL Prediction — experiment harness

Code and results for

> H. H. Le and K.-A. Nguyen, *Fisher Information-Guided Label Design for Remaining Useful
> Life Prediction: Closing the Gap Between Degradation Physics and Learning Targets*,
> Mechanical Systems and Signal Processing (under review, MSSP26-2154).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22069298.svg)](https://doi.org/10.5281/zenodo.22069298)

Archived at <https://doi.org/10.5281/zenodo.22069298>. That is the concept DOI: it always
resolves to the current version, which is what the paper cites.

Every table and figure in the paper is produced by a script in this repository, and the
result files those tables are read from are included, so each number can be checked without
re-running the training.

## Licence

MIT, see `LICENSE`. The two datasets are not covered by it and are not redistributed here.

## Contents

| | |
|---|---|
| `*.py` | the harness: shared library, protocol, and one script per experiment |
| `results/` | every result file the paper draws on — CSV summaries, per-run records, run logs |
| `figures/` | the figures as they appear in the paper |
| `pod_data.npz` | 0.19 MB derived export: bearing RMS health indicators and cell discharge capacities, enough to run the experiments without the raw archives |

## Which script produces which table or figure

| Paper | Script | Result file |
|---|---|---|
| Table 1 | analytic — quadrature of the closed form in Section 4 | — |
| Table 2 | analytic, except the battery row | `results/e9_eol_anchored_fits.csv` |
| Table 3 | the training configuration used throughout | — |
| Table 4 | `v17_synthetic.py` | `results/v17_runs.csv` |
| Table 5 | `v16_rmax.py` | `results/v16_FD00*_summary.csv` |
| Table 6 | `v18_cmapss_archs.py` | `results/v18_FD001_runs.csv` |
| Table 7 | `v3_challenge.py`, `v7_blend.py`, `v8_blend_fleet.py` | `results/v_final_all_protocols.csv` |
| Table 8 | `v21_residual_profile.py` | `results/v21.log`, `results/v21_residuals.csv` |
| Table 9 | `e9_eol_anchored_fits.py` | `results/e9_eol_anchored_fits.csv` |
| Figures 1–4 | `v25_figs1to4.py` | `figures/fig1.pdf` … `fig4.pdf` |
| Figures 5–9 | `v19_figures.py` | `figures/fig07_*.pdf` … `fig11_*.pdf` |
| Section 7.6, the three protocol defects | `e1_battery_recal.py`, `protocol_v2.py` | `results/e1_battery_saturation_diagnostic.csv` |
| Section 7.9, degradation model selection | `e8_model_selection.py`, `e9_eol_anchored_fits.py` | `results/e8_fits.csv`, `results/e8_fit.log` |
| Section 8.5, failure-threshold sensitivity | `e7_threshold.py` | `results/e7_battery.log` |

`protocol_v2.py` implements the corrected protocol of Section 7.6: `eol_anchored_soh` for the
end-of-life-anchored battery window, `deployable_hi` for the leak-free bearing health
indicator, and `saturation_report` for the saturation diagnostic.

## Running it

```
pip install -r requirements.txt
python e9_eol_anchored_fits.py
```

Scripts that only re-derive quantities from the files in `results/` — including
`e9_eol_anchored_fits.py` and the figure scripts — run as they are. Scripts that retrain a
model need the two public datasets.

### Datasets

Set `MSSP_DATA_ROOT` to a directory laid out as below. Neither dataset is redistributed here.

```
$MSSP_DATA_ROOT/
├── CMAPSSData/                                    train_FD00*.txt, test_FD00*.txt, RUL_FD00*.txt
├── NASABattery/                                   B0005.mat, B0006.mat, B0007.mat, B0018.mat
└── phm-ieee-2012-data-challenge-dataset-master/
    ├── Learning_set/
    ├── Test_set/
    └── Full_Test_Set/
```

* C-MAPSS turbofan and the NASA AMES battery set: NASA Prognostics Data Repository,
  <https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>
* PRONOSTIA bearings: IEEE PHM 2012 Prognostic Data Challenge.

```
export MSSP_DATA_ROOT=/path/to/data        # Windows: set MSSP_DATA_ROOT=D:\path\to\data
```

Without the raw archives, `import pod_shim` before `fisher_lab` redirects the bearing and
battery loaders to `pod_data.npz`, which carries the derived series the experiments consume.

## Reproducibility notes

* Three seeds (42, 7, 13) per configuration; tables report the mean, and `results/*_runs.csv`
  keeps the per-seed records.
* Training runs need a GPU to finish in reasonable time; the recorded runs took roughly
  three to ten minutes each.
* `_cache/` is regenerated on demand and is not tracked.
