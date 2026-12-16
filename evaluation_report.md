# IntelliRCA model evaluation - sample_sales.csv

## 1. Driver model (RandomForest)

Target: **Margin %** · 2,928 rows · target std = 7.67

**Cross-validated (5-fold, random split)**

| Model | R² (mean) | R² (std) | MAE | RMSE |
|---|---|---|---|---|
| Random forest (used in app) | 0.877 | 0.024 | 1.993 | 2.682 |
| Ridge regression (simple baseline) | 0.883 | 0.027 | 1.929 | 2.610 |
| Always predict the mean (no-skill) | -0.002 | 0.001 | 5.912 | 7.665 |

**Out-of-time test** (train on earliest 75 %, test on latest 25 %)

| Model | R² (out-of-time) | MAE |
|---|---|---|
| Random forest (used in app) | 0.412 | 3.243 |
| Ridge regression (simple baseline) | 0.884 | 2.175 |
| Always predict the mean (no-skill) | -0.024 | 6.764 |

**Importance stability over 5 random splits:** top factor = `Discount_Pct`, same top factor in 60% of runs, top-3 overlap = 1.00
Extreme target values capped before training: 3 row(s).

## 2a. Time-series anomaly detector

Series of 183 points; spikes injected at known positions (size in robust σ), 5 % of points per trial. Natural flag rate on the untouched series: 0.5%.

| Detector | Spike size (σ) | Precision | Recall | F1 | False alarms / 100 clean days |
|---|---|---|---|---|---|
| Robust rolling-median (used in app) | 3 | 0.897 | 0.226 | 0.361 | 0.135 |
| Plain global z-score (|z| > 3) | 3 | 1.000 | 0.007 | 0.015 | 0.000 |
| IsolationForest, fixed 15 % (v1 approach) | 3 | 0.188 | 0.567 | 0.283 | 12.693 |
| Robust rolling-median (used in app) | 4 | 0.966 | 0.415 | 0.580 | 0.077 |
| Plain global z-score (|z| > 3) | 4 | 1.000 | 0.007 | 0.015 | 0.000 |
| IsolationForest, fixed 15 % (v1 approach) | 4 | 0.246 | 0.741 | 0.370 | 11.787 |
| Robust rolling-median (used in app) | 6 | 0.973 | 0.919 | 0.945 | 0.135 |
| Plain global z-score (|z| > 3) | 6 | 1.000 | 0.004 | 0.007 | 0.000 |
| IsolationForest, fixed 15 % (v1 approach) | 6 | 0.316 | 0.948 | 0.474 | 10.692 |
| Robust rolling-median (used in app) | 10 | 0.978 | 1.000 | 0.989 | 0.116 |
| Plain global z-score (|z| > 3) | 10 | 1.000 | 0.015 | 0.029 | 0.000 |
| IsolationForest, fixed 15 % (v1 approach) | 10 | 0.332 | 1.000 | 0.498 | 10.474 |

**Threshold sweep for the app's detector** (mixed spike sizes 3-10σ)

| Threshold | Recall | Precision | False alarms / 100 clean days |
|---|---|---|---|
| 2.500 | 0.844 | 0.508 | 4.257 |
| 3.000 | 0.778 | 0.925 | 0.327 |
| 3.500 | 0.678 | 0.979 | 0.077 |
| 4.000 | 0.607 | 0.994 | 0.019 |
| 5.000 | 0.433 | 1.000 | 0.000 |

## 2b. Row-level outlier detector (IsolationForest)

3% of rows corrupted per trial.

| Injected problem | Detector | ROC-AUC | Avg precision | Precision @ flag | Recall @ flag |
|---|---|---|---|---|---|
| Cost × 4 (cost blow-up) | Multivariate IsolationForest (used in app) | 1.000 | 0.953 | 0.972 | 0.984 |
| Cost × 4 (cost blow-up) | Profit-only IsolationForest, 15 % (v1 approach) | 1.000 | 0.955 | 0.198 | 1.000 |
| Revenue × 0.25 (revenue crash) | Multivariate IsolationForest (used in app) | 0.993 | 0.773 | 0.687 | 0.695 |
| Revenue × 0.25 (revenue crash) | Profit-only IsolationForest, 15 % (v1 approach) | 0.994 | 0.803 | 0.198 | 1.000 |

## 3. Root-cause ranking

Revenue of one Product × Region segment was cut in the current 30-day window (16 possible segments); did the analysis point at it?

| Injected revenue drop | Top-1 is the segment or its parent | Exact segment in top-3 | Top-1 Product is correct |
|---|---|---|---|
| 5% | 0.950 | 0.725 | 0.750 |
| 10% | 0.975 | 0.900 | 1.000 |
| 20% | 1.000 | 1.000 | 1.000 |
| 40% | 1.000 | 1.000 | 1.000 |
