# WCRC

**Weather-Conditioned Residual Curve Correction for Day-Ahead Electricity Load Forecasting**

WCRC corrects a 24-hour load forecast using weather forecasts, calendar
information and the last 60 available daily residual curves.

## Reproduce the paper

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The CPU workflow starts from archived base forecasts, observed loads and weather
inputs. It recomputes WCRC predictions and ablations using fitted parameters.
Comparisons use archived daily errors and timing records. The seven base
forecasters and ten comparison methods do not need to be trained.

For a quick check, run `python verify.py --smoke` (New York, GRU).
Run `python verify.py` to check all 49 region–model pairs against archived
MAE and RMSE values. Averaging the percentage reductions equally across pairs
gives **13.36% for MAE** and **11.72% for RMSE**.

## Results

Run one experiment with `python reproduce.py --only main`, replacing `main`
with any option below. The scripts write CSV files to `results/`.

| Option | Paper | Output |
|---|---|---|
| `main` | Table 3 and data for Figs. 2–4 | `cells.csv` for each pair and `stats.csv` for paired comparisons with 14-day blocks |
| `annual` | Table 4 | `regions.csv` and `annual.csv` for LightGBM from 2023 to 2026 |
| `main` | Table 5 and Supplementary Tables C.1 and D.1 | `test_summary.csv` for forecast errors and ablations |
| `main` | Supplementary Table C.2 | `stats.csv` for 7-, 14- and 28-day blocks |
| `c3` | Supplementary Section C.3 | `c3.csv` for four parameter settings and `c3_paired.csv` for joint versus fixed parameters |
| `timing` | Table 6 | The terminal shows median daily times and New York GRU errors. Use `cells.csv` for mean reductions across all 49 pairs. |

For Supplementary Table C.1, select LightGBM and compute
`100 × (1 − WCRC error / ablated error)` for each region and metric.
The ablation columns start with `minus_WCM`, `minus_CHM` and `minus_ANE`.

The files label uncorrected forecasts as `raw` and WCRC as `prior` or `refit60`.
Other labels include `xie` (BC+EP), `liu` (LWEC), `delta` (δ-Adapter),
`hour` (hourly mean), `C120` (RBF + constant KRR), `W16` (weather KRR),
`gp` (daily GP) and `curve` (multi-output GP).

## Optional checks

- `python reproduce.py --refit --workers 3` re-estimates WCRC parameters for
  the main and annual experiments using the supplied validation data.
  Supplementary Section C.3 always uses the four archived fits.
- `python timing/benchmark.py` measures WCRC runtime on Windows with logical
  processor 2 available.
