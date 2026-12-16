# Response Curve Model

**Forecasting individual responses to a smartphone-use intervention**

People respond differently to an intervention that aims to reduce smartphone use: some barely change, some cut down and stay down, and others cut down at first and then drift back to their usual level. A model that forecasts only the next value of daily use cannot say which of these is happening. The response curve model forecasts daily screen time during the intervention and describes each person's response with 2 interpretable parameters.

- **Response Curve.** The forecast follows `y_hat(t) = b * (1 - s * exp(-k * t))`, where `b` is the person's usual daily use before the intervention, `s` is the initial response size, `k` is the recovery rate, and `t` is the number of days since the intervention started. `ln 2 / k` is the half-life of the response.
- **Sequence Encoder.** A hierarchical encoder reads the last 7 days of hourly use (24 steps per day, 8 features) and outputs `s` and `k` for each forecast. The curve does not depend on the encoder type; LSTM, GRU, Transformer, and TCN encoders are provided.
- **Consistency Loss.** Besides the forecast error, the same curve must also fit the intervention days already observed before the forecast origin. This keeps `s` and `k` identifiable and uses only past data.

The experiments below reproduce the main analysis (person-level 5-fold cross-validation of 79 participants, 3 models x 4 encoders, 5 training runs with different random seeds), the comparison with a weighted-average forecast, the ablation without the consistency loss, the sensitivity analyses, and every figure and table of the manuscript and its Multimedia Appendix 1.

## Installation

Run these commands from the repository root on Linux with Python 3.13. Training runs on CPU.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

The participant data are not publicly available because the raw logs contain identifiable information. They are available from the corresponding author on reasonable request. The code runs on any data set in the format below.

Place the raw logs (a ZIP file with one CSV file per participant) at `data/raw_logs.zip`, then build the hourly dataset.

```sh
python -m response_curve preprocess --raw data/raw_logs.zip --out data/processed
python -m response_curve quality --raw data/raw_logs.zip --processed data/processed --out runs/quality
```

Each CSV file needs the columns below. The file name gives the participant code (the part before the first `_`, for example `p001_device.csv` -> `p001`).

| Column | Contents |
| --- | --- |
| `timestamp_ms` | Unix time in milliseconds (converted to Asia/Seoul local time) |
| `screen_state` | Screen events ending in `SCREEN_ON` or `SCREEN_OFF` |
| `top_app` | Foreground app (package or display name) |
| `intervention_yn` | Intervention prompt flag; the first day with 1 is the intervention start |
| `device_id` | Device identifier |

The first command writes `data/processed/dataset_1h.npz` with `X` [participants, 35 days, 24 hours, 8 features: `usage_min, n_sessions, n_short_checks, hedonic_min, tod_sin, tod_cos, is_weekend, is_intervention`], daily use `y`, validity masks `X_mask` and `y_mask` (a valid day has at least 90% of the day logged), `t_intervention_day` (days since intervention start, negative before), and `participants`. If your data are already aggregated, any file with these arrays can be passed to `reproduce` with `--data`. The second command runs the data reliability checks. Its intermediate file `runs/quality/audit/raw_audit.pkl` keeps raw values such as Bluetooth device names, so do not share it.

## Quick start

Run the built-in tests with synthetic data, then train and evaluate one encoder on one fold.

```sh
python -m unittest discover -s tests -v
python -m response_curve reproduce --data data/processed/dataset_1h.npz \
  --backbones gru --folds 0 --skip sensitivity,holdout --out runs/example
```

The example writes `runs/example/cv/eval/metrics_summary.csv` and `runs/example/cv/types/`. These scores cover the selected fold only.

## Reproduce the experiments

Run the full analysis.

```sh
python -m response_curve reproduce --data data/processed/dataset_1h.npz \
  --workers 8 --out runs/full
```

This trains every model, evaluates them, compares the metrics with the values in the manuscript, and builds the figures and tables. Use `--stages train`, `--stages evaluate`, or `--stages figures` to run one stage. Finished training jobs are skipped when the same command runs again, so an interrupted run can be resumed. Lower `--workers` if memory is limited. The settings of the reported experiments are in [config/experiments.json](config/experiments.json). No hyperparameter was tuned: every model and encoder uses the same fixed settings (the defaults of `training/train_backbones.py`), and the sensitivity analyses check that the conclusions do not depend on them.

### Outputs

| Path within the run directory | Contents |
| --- | --- |
| `cv/eval/metrics_summary.csv` | MSE, RMSE, MAE, MAPE, and R² per encoder and model (mean and SD over 5 training runs) |
| `cv/eval/dm_test.csv`, `dm_vs_simple_baselines.csv` | Comparisons of the response curve model with the other models (person-level t test and Diebold-Mariano test) |
| `cv/eval/dm_vs_weighted_average.csv`, `weighted_average_alpha.csv` | Comparison of every model with the weighted-average forecast, and its weight per fold |
| `cv/eval/mse_by_type.csv` | MSE by observed response type (computed for each training run, then averaged) |
| `cv/eval/predictions_long.csv` | Every out-of-sample prediction (sample x model x training run) |
| `cv/types/` | Observed response types, intervention effect, and `s` and `k` by type (GRU response curve model) |
| `cv/input_length/`, `cv/horizon/` | Sensitivity to the input length (3-14 days) and the forecast horizon (1-7 days) |
| `cv/training_settings/` | Sensitivity to the training settings (learning rate, hidden size, consistency loss weight), one setting changed at a time |
| `tables/` | Person-level bootstrap 95% CIs |
| `tables/manuscript/` | Tables 1-6 and Multimedia Appendix Tables S1-S13 as CSV files (`Table1.csv`, ..., `TableS13.csv`) |
| `figures/` | Figures 1-7 and Multimedia Appendix Figures S1, S3, and S4 (PNG 600 dpi, PDF, SVG); Figure S2 is a screenshot of the intervention app |
| `reproduction_check.json` | Whether each model's MSE, MAPE, and R² match the stored reference metrics |

### Models

| Name in the manuscript | Name in the code |
| --- | --- |
| Standard forecast | `plain` |
| Baseline-informed forecast | `direct` |
| Response curve model (proposed) | `dyncons` |
| Response curve without the consistency loss (ablation) | `dynamics` |
| Last-3-day mean, preintervention mean | `last3_mean`, `baseline_mean` |
| Weighted-average forecast, `b + alpha * (last-3-day mean - b)` with `alpha` fitted on the training participants | `weighted_average` |

## Source code

- Command-line runner. [response_curve/\_\_main\_\_.py](response_curve/__main__.py)
- Sample construction and the response curve. [response_curve/core/](response_curve/core/)
- Preprocessing and data reliability checks. [response_curve/preprocessing/](response_curve/preprocessing/), [response_curve/data_quality/](response_curve/data_quality/)
- Model training. [response_curve/training/](response_curve/training/)
- Metrics, statistical tests, and bootstrap CIs. [response_curve/evaluation/](response_curve/evaluation/)
- Response types and `s`, `k` analysis. [response_curve/analysis/](response_curve/analysis/)
- Figures and tables. [response_curve/figures/](response_curve/figures/)
- Experiment settings and reference metrics. [config/](config/)
- Early checks not reported in the manuscript. [response_curve/legacy/](response_curve/legacy/)

## Citation

To be added after publication.
