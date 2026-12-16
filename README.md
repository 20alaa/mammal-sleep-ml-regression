# Modeling Total Sleep Time in Mammals (Supervised Regression)

An exploratory machine learning regression project analyzing physiological and ecological predictors of daily sleep duration (`total_sleep`) across mammal species using the OpenML Mammal Sleep dataset (`dataset_2191_sleep`).

## Overview & Methodology
- **Dataset:** 62 mammal species (58 valid records after removing rows with missing target values) across 7 physiological and ecological features.
- **Leakage-Free Pipeline:** Strict 80/20 train-test split (`random_state=42`). Median imputation (`SimpleImputer`), feature scaling (`StandardScaler`), and 5-fold cross-validation (`KFold`) were executed strictly inside the training set (`n = 46`) to prevent data leakage and keep the test set (`n = 12`) completely isolated.
- **Models Evaluated:** Linear Regression (Raw & Log+Scaled), Decision Tree Regressor, K-Nearest Neighbors (KNN), and Support Vector Regressor (RBF Kernel).

## Key Results

| Algorithm | Test MAE (hrs) | Test RMSE (hrs) | Test $R^2$ | 5-Fold CV $R^2$ (Train) | 5-Fold CV MAE (Train) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (Raw)** | 3.029 | 5.048 | -0.258 | **0.356** | **2.724** |
| **Linear Regression (Log + Scaled)** | 2.264 | 2.609 | 0.664 | 0.178 | 2.976 |
| **Decision Tree Regressor** | **1.973** | **2.480** | **0.696** | -0.339 | 3.888 |
| **KNN Regressor (k=5)** | 3.045 | 3.516 | 0.390 | 0.090 | 3.370 |
| **SVR (RBF Kernel)** | 2.674 | 3.402 | 0.429 | -0.030 | 3.493 |

![Model Evaluation Charts](report_charts.png)

## Findings & Limitations
- Selected strictly by training-set 5-fold CV MAE, **Linear Regression (Raw)** achieved the lowest training CV error (`2.724` hours), but exhibited sharp instability on the held-out test split (`Test R² = -0.258`) due to extreme body-mass outliers (e.g., African Elephant at 6,654 kg) and small sample size (`n = 58`).
- Future iterations require expanding sample size or employing outlier-robust regression methods (such as Huber regression or nested cross-validation).

## How to Run
```bash
pip install -r requirements.txt
python sleep_regression.py
