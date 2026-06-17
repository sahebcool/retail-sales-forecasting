# Retail Sales Forecasting — Time Series Analysis

**Author:** Amit Choudhury  
**Tools:** Python · pandas · NumPy · statsmodels (Holt-Winters, seasonal decomposition) · scikit-learn (metrics) · matplotlib  
**Domain:** Demand Forecasting | Time Series Analysis | Retail Analytics

---

## 📌 Project Overview

Analyzes 4 years (2022–2025) of daily retail sales data, decomposes trend and seasonality, and forecasts the next 90 days using Holt-Winters Exponential Smoothing — validated against a held-out test set.

---

## 📊 What This Project Does

| Step | Description |
|------|-------------|
| **Data Aggregation** | Daily and monthly sales rollups across 4 regions |
| **Seasonal Decomposition** | Splits time series into trend, seasonal, and residual components |
| **Forecasting Model** | Holt-Winters Exponential Smoothing with damped trend and yearly seasonality |
| **Model Validation** | Train/test split (last 90 days held out), MAE and MAPE evaluation |
| **90-Day Forecast** | Generates forward-looking sales forecast for next quarter planning |

---

## 📁 Project Structure

```
project5_sales_forecasting/
├── generate_data.py                 # Generates 4-year daily sales dataset
├── forecasting.py                   # Decomposition + forecasting + dashboard pipeline
├── sales_forecast_dashboard.png     # Final dashboard output
└── monthly_sales_kpi.csv            # Monthly KPI table with MoM/YoY growth (auto-generated)
```

---

## 🚀 How to Run

```bash
pip install pandas numpy statsmodels scikit-learn matplotlib

python generate_data.py
python forecasting.py
```

---

## 📈 Key Findings

- **Model accuracy:** 8.7% MAPE on 90-day held-out validation set — strong forecasting performance
- **Clear seasonal pattern:** Festive season (Oct–Nov) shows consistent demand spikes year-over-year
- **Next quarter forecast:** ~111,000 total units expected, averaging 1,238 units/day
- **YoY growth:** Consistent 15–22% year-over-year growth across recent months

---

## 🛠️ Skills Demonstrated

- Time series analysis — seasonal decomposition (trend/seasonal/residual)
- `statsmodels` — Holt-Winters Exponential Smoothing with damped trend
- Model validation — train/test split, MAE, MAPE evaluation metrics
- `pandas` — time series resampling, rolling aggregation, growth rate calculation (MoM/YoY)
