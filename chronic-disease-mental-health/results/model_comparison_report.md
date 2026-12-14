# Model Comparison Report

## 1. Classification: Moderate-to-Serious Psychological Distress (`K6SUM >= 5`)
- Train/Test Split: Participant-grouped (`DUPERSID`), 0 ID overlap; Train N=8,098, Test N=2,044.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy (0.5) | F1 (0.5) | F1 (Tuned) | Precision (Tuned) | Recall (Tuned) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | 0.7163 | 0.6764 | 0.4472 | 0.6267 | 0.4394 | 0.4555 | 0.3368 | 0.7036 |
| random_forest | 0.7286 | 0.6979 | 0.4585 | 0.6781 | 0.4650 | 0.4637 | 0.3687 | 0.6245 |
| xgboost | 0.7321 | 0.7016 | 0.4662 | 0.6453 | 0.4689 | 0.4688 | 0.3550 | 0.6897 |

**Best Classifier (by Test ROC-AUC & PR-AUC)**: `xgboost`

## 2. Secondary Classification Check: Positive Depression Screen (`PHQ2 >= 3`)
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1 (Tuned) |
|---|---:|---:|---:|---:|
| logistic_regression | 0.7480 | 0.7564 | 0.2535 | 0.3151 |
| random_forest | 0.7477 | 0.7539 | 0.2539 | 0.3153 |
| xgboost | 0.7497 | 0.7638 | 0.2807 | 0.3195 |

## 3. Continuous Regression: VR-12 Mental Component Summary (`VMCS`) & `K6SUM`
| Target | Model | CV R2 | Test MAE | Test MSE | Test RMSE | Test R2 |
|---|---|---:|---:|---:|---:|---:|
| VMCS | linear_ridge | 0.1306 | 6.9290 | 79.4204 | 8.9118 | 0.1147 |
| VMCS | random_forest_regressor | 0.1520 | 6.7650 | 76.7714 | 8.7619 | 0.1443 |
| VMCS | xgboost_regressor | 0.1586 | 6.7674 | 76.4340 | 8.7427 | 0.1480 |
| K6SUM | linear_ridge | 0.1524 | 2.8645 | 15.5379 | 3.9418 | 0.1440 |
| K6SUM | random_forest_regressor | 0.1761 | 2.8208 | 15.0660 | 3.8815 | 0.1700 |
| K6SUM | xgboost_regressor | 0.1852 | 2.8082 | 14.9493 | 3.8664 | 0.1764 |
