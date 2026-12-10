# E-commerce Sales Forecasting

Time-series analysis and short-term revenue forecasting on the Kaggle **Online Retail II** dataset (~1.07M UK & international e-commerce transactions from Dec 2009 to Nov 2011).

This project focuses on building a **leak-free** chronological forecasting pipeline to predict next-week (6-trading-day) average daily revenue, comparing Linear Regression, a tuned Decision Tree, and a tuned XGBoost model.

---

## Dataset & Cleaning

- **Source:** [Online Retail II (Kaggle / UCI)](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
- **Raw rows:** 1,067,371 transactions (`2009-12-01` to `2011-12-09`)
- **Clean rows:** 1,011,329 transactions (`2009-12-01` to `2011-11-30`), totaling **£17,942,039.32** across **38,522** orders and **5,819** identified customers.
- **Cleaning steps:**
  1. Removed cancelled invoices (`Invoice` starting with `C`) and non-positive quantities/prices.
  2. Filtered non-product ledger codes (`POST`, `DOT`, `M`, `BANK CHARGES`, `AMAZONFEE`, `B`, `D`, `CRUK`, etc.).
  3. Excluded the incomplete 9-day December 2011 tail.
  4. Capped extreme B2B line-item outliers above the 99.9th percentile (£750.00) to prevent single bulk orders from distorting daily demand patterns.

---

## Exploratory Findings

- **Strong Q4 Seasonality:** Average monthly revenue in Q4 (Oct–Dec) is **+70.8%** higher than Jan–Sep, peaking in **November 2011 (£1,351,688.34)**.
- **Market Concentration:** The **United Kingdom** accounts for **85.0%** of total clean revenue.
- **Trading Schedule:** Orders occur Sunday–Friday (the store is closed on Saturdays).

![Monthly Revenue & Order Volume](outputs/01_monthly_revenue_trend.png)
![Seasonality and Top Markets](outputs/02_seasonality_and_top_markets.png)

---

## Forecasting Methodology

- **Target:** Non-overlapping 6-trading-day (1-week) ahead rolling average daily revenue (`567` trading days).
- **Features (27 total, strictly observed up to forecast origin $t$):**
  - Cyclical & calendar: `Sin_DOY`, `Cos_DOY`, `DayOfWeek`, `Month`, `Quarter`, `WeekOfYear`, `Is_Q4`.
  - Rolling demand & momentum: 6/12/24-day rolling revenue means, 6/18-day exponential moving averages, 6-to-24-day momentum ratio, rolling order/customer counts, and rolling average order value (AOV).
  - Lags: Revenue and order counts at lags `0, 1, 2, 6, 12`.
- **Validation:** Chronological **80/20 train/test split** (no random shuffling) with `TimeSeriesSplit(n_splits=5)` + `GridSearchCV` for hyperparameter tuning.

---

## Results (Chronological Holdout Set)

| Model | $R^2$ | MAE (£) | RMSE (£) | MAPE |
|---|---:|---:|---:|---:|
| **XGBoost (Tuned)** | **0.7084** | **4,530.33** | **5,370.97** | **12.23%** |
| Linear Regression | 0.5868 | 5,419.69 | 6,393.39 | 15.29% |
| Decision Tree (Tuned) | 0.2170 | 6,830.15 | 8,800.82 | 17.59% |

Tuned XGBoost reduced MAE by **16.4%** compared to Linear Regression on the out-of-time test set, which includes the Q4 2011 holiday ramp-up.

![Model Comparison Forecast](outputs/03_model_comparison_forecast.png)
![Feature Importance](outputs/04_feature_importance.png)

---

## How to Run

1. Clone the repository and install dependencies:
   ```bash
   git clone <your-repo-url>
   cd ecommerce-sales-forecasting
   pip install -r requirements.txt
   ```
2. Download `online_retail_II.csv` from Kaggle and place it in the project root directory (it is excluded from git via `.gitignore`).
3. Run the script:
   ```bash
   python sales_forecasting.py
   ```
   Metrics print to stdout and charts are saved to `outputs/`.
