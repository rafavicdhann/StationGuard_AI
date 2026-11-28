# StationGuard AI
### Adaptive Short-Term PM2.5 Forecasting System

StationGuard AI is an experimental short-term air-quality forecasting system that predicts **PM2.5 concentration one hour ahead** across 31 cities in Indonesia.

The project investigates how a machine-learning model and a simple persistence baseline behave under different pollution conditions. It combines **LightGBM Regression** and **Persistence Forecasting** through an experimental adaptive hybrid selection rule.

> **Research note:** The dataset contains modelled air-quality estimates from CAMS Global accessed through Open-Meteo. These values are not direct measurements from ground-based air-quality monitoring sensors.

---

## 1. Project Overview

Air-quality conditions can change over time, and forecasting models may behave differently during ordinary conditions and abrupt pollution episodes.

StationGuard AI evaluates three forecasting approaches:

1. **Persistence** — uses the latest available PM2.5 observation as the next-hour forecast.
2. **Global LightGBM** — learns temporal patterns from historical observations across the 31 cities.
3. **Adaptive Hybrid** — selects between LightGBM and Persistence according to the current PM2.5 concentration.

The project focuses not only on average forecasting performance, but also on model behaviour under changing data distributions, including an extreme pollution episode observed in Palangka Raya.

### Research objectives

- Develop a one-hour-ahead PM2.5 forecasting pipeline.
- Compare LightGBM against a persistence baseline.
- Evaluate performance across multiple Indonesian cities.
- Investigate model behaviour during historical and recent pollution episodes.
- Explore an adaptive model-selection strategy for differing pollution conditions.

### Scope

| Item | Description |
|---|---|
| Prediction target | PM2.5 concentration |
| Forecast horizon | 1 hour ahead |
| Geographic coverage | 31 cities in Indonesia |
| Data frequency | Hourly |
| Main model | LightGBM Regressor |
| Baseline | Persistence |
| Evaluation | Chronological validation and testing |

---

## 2. Dataset

**Dataset:** [Indonesia Air Quality: Hourly PM2.5, 31 Cities](https://www.kaggle.com/datasets/danielaijdkx/indonesia-air-quality-hourly-pm25)

The dataset contains hourly air-quality variables for 31 Indonesian cities. The project uses the hourly dataset as the primary source for feature engineering and model development.

### Dataset files

- `idn_air_quality_hourly.parquet` — primary hourly air-quality observations.
- `cities.csv` — city metadata.
- `idn_air_quality_daily.csv` — daily aggregated air-quality data.

### Data provenance and limitation

The air-quality values are modelled estimates from **CAMS Global via Open-Meteo**, not direct ground-station sensor readings. Therefore, the experiments evaluate forecasting performance on this modelled dataset and should not be interpreted as validation against physical monitoring stations.

---

## 3. Methodology

### 3.1 Target construction

For each city, the target is the PM2.5 concentration one hour after the prediction time:

\[
y_t = PM2.5_{t+1}
\]

The current observation (`lag_0h`) is available at prediction time and is therefore a valid input for a one-hour-ahead forecast.

### 3.2 Feature engineering

The model uses 24 temporal features:

- **Lag features:** PM2.5 values at 0, 1, 2, 3, 6, 12, 24, 48, 72, and 168 hours before the target.
- **Rolling statistics:** moving averages over 3, 6, 12, 24, and 168 hours, plus 24-hour rolling standard deviation.
- **Change features:** one-hour and three-hour PM2.5 changes.
- **Cyclical time features:** sine and cosine encodings for hour, weekday, and day of year.

### 3.3 Leakage prevention

The pipeline is designed to use only information available at prediction time:

- Input features use current and historical observations only.
- Rolling statistics are calculated from current and previous observations.
- The target is shifted one hour into the future.
- Data is split chronologically using the target timestamp.
- Future observations are not used as input features.

### 3.4 Chronological evaluation

The global experiment uses the following periods:

| Split | Period |
|---|---|
| Training | Target timestamps before March 2026 |
| Validation | March–June 2026 |
| Testing | July–November 2026 |

A separate historical backtest is conducted for Palangka Raya:

| Split | Period |
|---|---|
| Training | Before 1 June 2023 |
| Validation | 1 June–31 August 2023 |
| Testing | 1 September–30 November 2023 |

The validation data is used for early stopping and selection of the hybrid threshold. Test data is reserved for final evaluation.

---

## 4. Forecasting Approaches

### Persistence baseline

The persistence forecast assumes the next-hour PM2.5 concentration remains equal to the latest observation:

\[
\hat{y}_{t+1} = PM2.5_t
\]

This baseline is important because short-horizon forecasting can be difficult to improve upon when consecutive hourly observations are strongly correlated.

### LightGBM

The main machine-learning model is `LGBMRegressor` with an L1 regression objective.

| Parameter | Value |
|---|---:|
| Objective | `regression_l1` |
| Estimators | 2,000 |
| Learning rate | 0.03 |
| Number of leaves | 31 |
| Maximum depth | -1 |
| Minimum child samples | 20 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| L1 regularization | 0.1 |
| L2 regularization | 0.1 |
| Early stopping | 100 rounds |
| Random seed | 42 |

The global model is trained across the cities. A separate LightGBM model is trained for the Palangka Raya historical backtest.

### Adaptive Hybrid

The experimental hybrid rule is:

\[
\hat{y}_{t+1} =
\begin{cases}
\hat{y}_{LightGBM}, & PM2.5_t \leq 25\\
PM2.5_t, & PM2.5_t > 25
\end{cases}
\]

The threshold of 25 is selected using the Palangka Raya historical validation period (June–August 2023), then held fixed during the corresponding test period.

**Important:** This threshold is an experimental, validation-derived rule for the Palangka Raya analysis. It has not been established as a universal or optimal threshold for all cities.

---

## 5. Experimental Results

The following results are from the experiment recorded in the accompanying notebook. MAE, RMSE, and Median Absolute Error are reported in the dataset's PM2.5 concentration units.

### Global test results

| Model | MAE | RMSE | Median AE |
|---|---:|---:|---:|
| Persistence | 5.830 | **29.612** | 1.300 |
| Global LightGBM | 8.701 | 79.106 | **0.896** |
| Hybrid (threshold = 25) | **5.659** | 29.589 | 1.031 |

LightGBM has a lower median absolute error, while Persistence has lower overall MAE and RMSE. The global result is strongly affected by the extreme Palangka Raya episode.

### Results excluding Palangka Raya

| Model | MAE | RMSE | Median AE |
|---|---:|---:|---:|
| Persistence (30 cities) | 3.817 | **9.055** | 1.200 |
| LightGBM (30 cities) | **2.978** | 9.699 | **0.863** |

Across the 30 cities excluding Palangka Raya, LightGBM reduces MAE by approximately **21.99%** relative to Persistence. It achieves a lower MAE in 27 of the 31 cities in the full city-level comparison; the remaining four cities are Ternate, Jambi, Banjarmasin, and Palangka Raya.

### Palangka Raya 2026 test results

| Model | MAE | RMSE | Median AE |
|---|---:|---:|---:|
| Persistence | 66.198 | 157.234 | 12.600 |
| Global LightGBM | 180.399 | 437.227 | **10.109** |
| Hybrid (threshold = 25) | **66.094** | **157.229** | 12.550 |

The global LightGBM model struggles with the extreme pollution distribution in this test period. The hybrid result is close to Persistence, with a small MAE improvement of approximately 0.16%.

### Palangka Raya historical 2023 backtest

| Model | MAE | RMSE | Median AE |
|---|---:|---:|---:|
| Persistence | 9.919 | 20.154 | 2.800 |
| Historical LightGBM | 45.958 | 88.182 | 5.833 |
| Hybrid (threshold = 25) | **9.837** | **20.147** | **2.700** |

The hybrid improves MAE by approximately 0.82% over Persistence in this historical test. The improvement is modest; the result should not be described as a large accuracy gain.

### Main observations

1. LightGBM reduces MAE in most cities, particularly when the test distribution is closer to the conditions represented in training data.
2. Extreme distribution shifts in Palangka Raya substantially increase LightGBM's MAE and RMSE.
3. Persistence is a strong short-horizon baseline and can be more robust when concentrations rise beyond the model's training support.
4. The hybrid approach retains performance close to Persistence in the Palangka Raya experiments, while selecting LightGBM under lower current PM2.5 conditions.
5. The hybrid threshold and its generalisability require further evaluation across cities and additional pollution episodes.


## 6. Visual Results

The following figures are generated by the accompanying notebook and illustrate the temporal patterns, forecasting behaviour, and learned feature importance. They are included as supporting visual evidence for the experiments.

### Palangka Raya PM2.5 history

![Historical PM2.5 concentration in Palangka Raya](assets/palangka_raya_pm25.png)

*The historical series shows pronounced pollution episodes, including the extreme modelled values observed in 2026. These are CAMS Global estimates, not direct sensor measurements.*

### One-hour-ahead forecast comparison

![One-hour-ahead forecast comparison in Palangka Raya](assets/palangka_2026_forecast_comparison.png)

*Example seven-day test-window comparison between actual values, Persistence, LightGBM, and Hybrid forecasts. This plot is an illustrative segment, not the entire test period.*

### Historical 2023 backtest

![Historical 2023 forecast comparison](assets/historical_2023_forecast.png)

*Historical test-period comparison for Palangka Raya (September–November 2023).*

### Global LightGBM feature importance

![Global LightGBM feature importance](assets/feature_importance.png)

*Top 15 features ranked by the model's built-in importance. Feature importance indicates model usage, not causal influence.*


---

## 7. Repository Structure

The notebook expects the following directory structure in Google Drive:

```text
StationGuard_AI/
├── dataset/
│   ├── cities.csv
│   ├── idn_air_quality_daily.csv
│   └── idn_air_quality_hourly.parquet
│
├── models/
│   ├── stationguard_global_lightgbm.pkl
│   ├── stationguard_palangka_2023_lightgbm.pkl
│   ├── feature_columns.json
│   └── hybrid_config.json
│
└── results/
    ├── global_model_metrics.csv
    ├── non_palangka_metrics.csv
    ├── city_level_metrics.csv
    ├── global_hybrid_metrics.csv
    ├── palangka_2026_metrics.csv
    ├── historical_2023_metrics.csv
    ├── historical_regime_analysis.csv
    ├── feature_importance.csv
    ├── palangka_2026_predictions.csv
    ├── historical_2023_predictions.csv
    ├── experiment_metadata.json
    └── figures/
        ├── hourly_pm25_pattern.png
        ├── daily_pm25_trend.png
        ├── palangka_raya_pm25.png
        ├── palangka_2026_forecast_comparison.png
        ├── historical_2023_forecast.png
        └── feature_importance.png
```

The experiment notebook referenced by this project is `StationGuard_AI_CAC_2026.ipynb`, but it is not included in this repository. The README figures are stored in the accompanying `assets/` directory.

---

## 8. How to Run

The experiment notebook is designed to run in **Google Colab** and save generated artifacts to Google Drive. The notebook itself is not included in this repository; these steps apply once it is available.

1. Upload `StationGuard_AI_CAC_2026.ipynb` to Google Colab.
2. Place the dataset files in `MyDrive/StationGuard_AI/dataset/`.
3. Run the notebook cells sequentially from top to bottom.
4. When prompted, authorize Google Drive access.
5. The notebook creates the `models/` and `results/` directories and saves trained models, metrics, predictions, metadata, and figures.

### Main Python dependencies

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- LightGBM
- joblib
- pyarrow (for reading Parquet files)

Google Colab generally provides many of these packages. If a required package is missing, install it in a notebook cell, for example:

```python
!pip install lightgbm pyarrow joblib
```

---

## 9. SDG Alignment

StationGuard AI is connected to the following Sustainable Development Goals:

- **SDG 3 — Good Health and Well-being:** air-quality information can support awareness of pollution conditions that may affect public health.
- **SDG 11 — Sustainable Cities and Communities:** city-level air-quality forecasting can contribute to environmental monitoring and more informed urban planning.
- **SDG 13 — Climate Action:** analysing air-quality patterns and pollution episodes can support environmental observation and climate-related awareness.

These are intended areas of contribution. The current notebook evaluates forecasting models and does not independently measure public-health, urban-policy, or climate outcomes.

---

## 10. Limitations and Future Work

### Limitations

- The dataset contains modelled CAMS Global estimates, not direct ground-based sensor measurements.
- The forecast horizon is limited to one hour.
- The hybrid threshold is derived from Palangka Raya validation data and is not proven to generalise to every city.
- The historical backtest covers one city and a limited number of pollution episodes.
- Tree-based regression may underpredict extreme values outside the range sufficiently represented in training data.
- The current experiment does not provide uncertainty estimates or a live operational monitoring service.

### Future work

Potential extensions include:

- Evaluating city-specific or context-aware adaptive thresholds.
- Testing the approach across more cities and independent extreme-pollution episodes.
- Incorporating meteorological variables and additional environmental predictors.
- Adding prediction intervals or uncertainty estimation.
- Evaluating longer forecasting horizons.
- Validating forecasts against ground-based monitoring stations when suitable observations are available.

---

## 11. Project Status

This repository documents an experimental forecasting and evaluation pipeline for the CAC 2026 project. The notebook, trained model artifacts, evaluation tables, prediction outputs, and figures form the research deliverables.

**StationGuard AI — Adaptive Short-Term PM2.5 Forecasting System**
