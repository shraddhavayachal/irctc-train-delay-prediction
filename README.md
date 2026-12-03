# IRCTC Train Delay Prediction System

> Supervised Machine Learning pipeline for forecasting Indian Railways (IRCTC) train arrival delays using route, train category, seasonal weather, congestion, and departure telemetry.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Verified-1E8449?style=flat-square)

---

## Overview

Railway arrival delays across high-density Indian corridors are driven by interacting operational and environmental factors such as departure delay propagation, dense winter fog, monsoon disruptions, corridor congestion, and train priority class. This project implements a complete **end-to-end supervised ML pipeline** covering dataset generation, preprocessing (`StandardScaler` + `OneHotEncoder`), 5-fold cross-validated model benchmarking, visualization, and CLI inference.

## System Pipeline

```mermaid
flowchart LR
    A[Operational & Weather Data] --> B[ColumnTransformer\nStandardScaler + OneHotEncoder]
    B --> C[Model Benchmark\nRidge / Random Forest / Gradient Boosting]
    C --> D[Best Model Export\nJoblib Pipeline]
    D --> E[CLI Delay Forecast\nMinutes + Risk Tier]
```

## Model Benchmarks (2,500 Trips, 8 Major Corridors)

| Model | 5-Fold CV R² | Test R² | Test MAE (min) | Test RMSE (min) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** *(Selected)* | **0.8960** | **0.9045** | **5.97** | **7.48** |
| **Gradient Boosting Regressor** | **0.8997** | 0.8962 | 6.16 | 7.80 |
| **Random Forest Regressor** | 0.8446 | 0.8534 | 7.12 | 9.27 |

### Evaluation Visual
![Actual vs Predicted Arrival Delays](outputs/actual_vs_predicted.png)

## Project Structure

```text
irctc-train-delay-prediction/
├── data/
│   └── irctc_train_delays.csv     # 2,500-trip corridor dataset
├── outputs/
│   ├── actual_vs_predicted.png    # Parity plot for held-out test set
│   └── metrics.json               # Logged benchmark metrics
├── src/
│   ├── generate_dataset.py        # Reproducible corridor & weather data generator
│   ├── train_model.py             # Multi-model CV training, evaluation & plotting
│   └── predict.py                 # CLI arrival delay inference tool
└── requirements.txt
```

## Quick Start

```bash
git clone https://github.com/shraddhavayachal/irctc-train-delay-prediction.git
cd irctc-train-delay-prediction
pip install -r requirements.txt

# 1. Generate dataset & train models
python src/generate_dataset.py
python src/train_model.py

# 2. Run CLI prediction
python src/predict.py --route Mumbai-Delhi --train-type Superfast --season Winter --weather Fog --departure-delay 18
```

## Author

**Shraddha Satish Vayachal** — B.E. Automation & Robotics, VESIT Mumbai | [LinkedIn](https://www.linkedin.com/in/shraddha-vayachal) | [GitHub](https://github.com/shraddhavayachal)
