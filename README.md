# StationGuard AI

**Adaptive short-term PM2.5 forecasting for 31 Indonesian cities.**

StationGuard AI compares a one-hour-ahead LightGBM forecast with a persistence
baseline and an experimental adaptive hybrid. The project includes the
hourly/daily datasets, trained model artifacts, evaluation results, and figures
in [`StationGuard_AI/`](StationGuard_AI/).

> **Data note:** Air-quality values are CAMS Global model estimates accessed
> through Open-Meteo, not direct measurements from ground-based monitoring
> stations.

## Results at a glance

| Test set | Approach | MAE |
|---|---|---:|
| All 31 cities | Persistence | 5.830 |
| All 31 cities | LightGBM | 8.701 |
| All 31 cities | Hybrid (threshold 25) | 5.659 |
| 30 cities excluding Palangka Raya | Persistence | 3.817 |
| 30 cities excluding Palangka Raya | LightGBM | 2.978 |

Results are in the dataset's PM2.5 concentration units. The extreme Palangka
Raya distribution shift substantially affects global error metrics; the
hybrid threshold is experimental and should not be treated as a universal rule.

## Project contents

- [`dataset/`](StationGuard_AI/dataset/) - hourly and daily data and city metadata.
- [`models/`](StationGuard_AI/models/) - trained LightGBM models and configuration.
- [`results/`](StationGuard_AI/results/) - metrics, predictions, and figures.
- [`descrip/README.md`](StationGuard_AI/descrip/README.md) - full methodology,
  evaluation details, limitations, and visual results.

![Palangka Raya PM2.5 history](StationGuard_AI/descrip/assets/palangka_raya_pm25.png)

## Reproducibility

The experiment notebook referenced in the detailed documentation is not
included in this repository. See the detailed
[README](StationGuard_AI/descrip/README.md) for the intended Google Colab
workflow, dependencies, methodology, and experiment limitations.
