"""E-commerce Sales Forecasting using Kaggle's Online Retail II Dataset.

Performs data cleaning, time-series exploratory analysis, leak-free feature
engineering, and chronological forecasting with Linear Regression, Decision Tree,
and hyperparameter-tuned XGBoost models.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "online_retail_II.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "AMAZONFEE",
    "B",
    "D",
    "CRUK",
    "ADJUST",
    "ADJUST2",
    "S",
    "TEST001",
    "TEST002",
}


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw transactions, remove cancellations/anomalies, and return clean data + stats."""
    raw = pd.read_csv(csv_path)
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])

    clean = raw[
        (~raw["Invoice"].astype(str).str.startswith("C"))
        & (raw["Quantity"] > 0)
        & (raw["Price"] > 0)
        & (~raw["StockCode"].astype(str).isin(NON_PRODUCT_CODES))
        & (raw["InvoiceDate"] < "2011-12-01")
    ].copy()
    clean["Revenue"] = clean["Quantity"] * clean["Price"]

    # Cap extreme B2B wholesale line-item outliers above the 99.9th percentile
    outlier_cap = clean["Revenue"].quantile(0.999)
    clean = clean[clean["Revenue"] <= outlier_cap].copy()

    stats = {
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "total_revenue": clean["Revenue"].sum(),
        "unique_orders": clean["Invoice"].nunique(),
        "unique_customers": clean["Customer ID"].nunique(),
        "date_min": clean["InvoiceDate"].min(),
        "date_max": clean["InvoiceDate"].max(),
        "outlier_cap": outlier_cap,
    }
    return clean, stats


def build_daily_features(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate to daily trading level and engineer leak-free lag/rolling/calendar features."""
    daily = (
        clean_df.groupby(clean_df["InvoiceDate"].dt.floor("D"))
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("Invoice", "nunique"),
            Units=("Quantity", "sum"),
            Customers=("Customer ID", "nunique"),
        )
        .reset_index()
        .rename(columns={"InvoiceDate": "Date"})
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # Target: non-overlapping 6-trading-day (1-week) ahead rolling average daily revenue
    daily["Target_NextWeek"] = daily["Revenue"].rolling(6).mean().shift(-6)

    # Calendar & cyclical seasonality features
    daily["DayOfWeek"] = daily["Date"].dt.dayofweek
    daily["Month"] = daily["Date"].dt.month
    daily["Quarter"] = daily["Date"].dt.quarter
    daily["WeekOfYear"] = daily["Date"].dt.isocalendar().week.astype(int)
    daily["Is_Q4"] = daily["Month"].isin([10, 11, 12]).astype(int)
    day_of_year = daily["Date"].dt.dayofyear
    daily["Sin_DOY"] = np.sin(2 * np.pi * day_of_year / 365.25)
    daily["Cos_DOY"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Rolling demand & momentum features (strictly observed up to day t)
    daily["RollMean_6"] = daily["Revenue"].rolling(6).mean()
    daily["RollMean_12"] = daily["Revenue"].rolling(12).mean()
    daily["RollMean_24"] = daily["Revenue"].rolling(24).mean()
    daily["RollEWM_6"] = daily["Revenue"].ewm(span=6, adjust=False).mean()
    daily["RollEWM_18"] = daily["Revenue"].ewm(span=18, adjust=False).mean()
    daily["Momentum_6_24"] = daily["RollMean_6"] / (daily["RollMean_24"] + 1e-6)
    daily["Ord_RollMean_6"] = daily["Orders"].rolling(6).mean()
    daily["Ord_RollMean_12"] = daily["Orders"].rolling(12).mean()
    daily["Cust_RollMean_6"] = daily["Customers"].rolling(6).mean()
    daily["AOV_RollMean_6"] = daily["RollMean_6"] / (daily["Ord_RollMean_6"] + 1e-6)

    for lag in [0, 1, 2, 6, 12]:
        daily[f"Rev_Lag_{lag}"] = daily["Revenue"].shift(lag)
        daily[f"Ord_Lag_{lag}"] = daily["Orders"].shift(lag)

    model_df = daily.dropna().reset_index(drop=True)
    exclude_cols = {"Date", "Revenue", "Orders", "Units", "Customers", "Target_NextWeek"}
    feature_cols = [c for c in model_df.columns if c not in exclude_cols]
    return model_df, feature_cols


def generate_eda_charts(clean_df: pd.DataFrame, output_dir: Path) -> dict:
    """Create time-series EDA visualizations and return key business insights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Monthly Revenue & Order Volume Trend
    monthly = (
        clean_df.set_index("InvoiceDate")
        .resample("ME")
        .agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique"))
    )
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(monthly.index, monthly["Revenue"] / 1e3, marker="o", color="#1f77b4", linewidth=2.2, label="Revenue (£K)")
    ax1.set_ylabel("Monthly Revenue (£ Thousands)", color="#1f77b4", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_title("Monthly E-commerce Revenue & Order Volume (Dec 2009 – Nov 2011)", fontsize=13, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.bar(monthly.index, monthly["Orders"], width=18, alpha=0.22, color="#ff7f0e", label="Orders")
    ax2.set_ylabel("Monthly Orders", color="#d95f02", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    fig.tight_layout()
    fig.savefig(output_dir / "01_monthly_revenue_trend.png", dpi=150)
    plt.close(fig)

    # 2. Day-of-Week & Top Markets
    daily_rev = (
        clean_df.groupby(clean_df["InvoiceDate"].dt.floor("D"))
        .agg(Revenue=("Revenue", "sum"))
        .reset_index()
    )
    daily_rev["DayName"] = daily_rev["InvoiceDate"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Sunday"]
    dow_mean = daily_rev.groupby("DayName")["Revenue"].mean().reindex(day_order)

    top_countries = (
        clean_df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(5)
    )
    uk_share = top_countries.iloc[0] / clean_df["Revenue"].sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(x=dow_mean.index, y=dow_mean.values / 1e3, ax=axes[0], color="#2b8cbe")
    axes[0].set_title("Average Daily Revenue by Day of Week", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Avg Daily Revenue (£K)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(x=top_countries.values / 1e6, y=top_countries.index, ax=axes[1], color="#31a354")
    axes[1].set_title("Top 5 Markets by Total Revenue", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Total Revenue (£ Millions)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "02_seasonality_and_top_markets.png", dpi=150)
    plt.close(fig)

    q4_avg = monthly[monthly.index.month.isin([10, 11, 12])]["Revenue"].mean()
    non_q4_avg = monthly[~monthly.index.month.isin([10, 11, 12])]["Revenue"].mean()
    return {
        "peak_month": monthly["Revenue"].idxmax().strftime("%Y-%m"),
        "peak_month_rev": monthly["Revenue"].max(),
        "q4_lift_pct": (q4_avg / non_q4_avg - 1) * 100,
        "uk_share_pct": uk_share,
    }


def train_and_evaluate(model_df: pd.DataFrame, feature_cols: list[str], output_dir: Path) -> pd.DataFrame:
    """Train Linear Regression, tuned Decision Tree, and tuned XGBoost chronologically."""
    split_idx = int(len(model_df) * 0.8)
    X_train, X_test = model_df[feature_cols].iloc[:split_idx], model_df[feature_cols].iloc[split_idx:]
    y_train, y_test = model_df["Target_NextWeek"].iloc[:split_idx], model_df["Target_NextWeek"].iloc[split_idx:]
    test_dates = model_df["Date"].iloc[split_idx:]

    tscv = TimeSeriesSplit(n_splits=5)

    # 1. Linear Regression
    lr_pipe = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    lr_pipe.fit(X_train, y_train)

    # 2. Decision Tree (TimeSeriesSplit GridSearch)
    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid={"max_depth": [3, 4, 5, 6], "min_samples_leaf": [5, 8, 12, 16]},
        cv=tscv,
        scoring="r2",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)
    best_dt = dt_grid.best_estimator_

    # 3. XGBoost (TimeSeriesSplit GridSearch)
    xgb_grid = GridSearchCV(
        XGBRegressor(random_state=42, objective="reg:squarederror"),
        param_grid={
            "n_estimators": [120, 180, 250],
            "max_depth": [2, 3, 4],
            "learning_rate": [0.03, 0.05],
            "subsample": [0.8],
            "colsample_bytree": [0.7, 0.85],
            "reg_lambda": [5.0, 10.0],
        },
        cv=tscv,
        scoring="r2",
        n_jobs=-1,
    )
    xgb_grid.fit(X_train, y_train)
    best_xgb = xgb_grid.best_estimator_

    models = {
        "Linear Regression": lr_pipe,
        "Decision Tree (Tuned)": best_dt,
        "XGBoost (Tuned)": best_xgb,
    }

    results = []
    predictions = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        results.append(
            {
                "Model": name,
                "R2": r2_score(y_test, pred),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": root_mean_squared_error(y_test, pred),
                "MAPE": mean_absolute_percentage_error(y_test, pred) * 100,
            }
        )

    # Plot Actual vs Predicted on Test Set
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(test_dates, y_test / 1e3, label="Actual Next-Week Avg Daily Revenue", color="black", linewidth=2.4)
    colors = {"Linear Regression": "#1f77b4", "Decision Tree (Tuned)": "#ff7f0e", "XGBoost (Tuned)": "#2ca02c"}
    styles = {"Linear Regression": "--", "Decision Tree (Tuned)": ":", "XGBoost (Tuned)": "-."}
    for name, pred in predictions.items():
        ax.plot(test_dates, pred / 1e3, label=name, color=colors[name], linestyle=styles[name], linewidth=1.8)
    ax.set_title("Chronological Test Set: Next-Week Daily Revenue Forecast", fontsize=13, fontweight="bold")
    ax.set_ylabel("Avg Daily Revenue (£ Thousands)")
    ax.set_xlabel("Forecast Origin Date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "03_model_comparison_forecast.png", dpi=150)
    plt.close(fig)

    # Plot Top 12 XGBoost Feature Importances
    importances = pd.Series(best_xgb.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=importances.values, y=importances.index, ax=ax, color="#2ca02c")
    ax.set_title("Top 12 Feature Importances (Tuned XGBoost)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gain Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "04_feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"Best Decision Tree params: {dt_grid.best_params_}")
    print(f"Best XGBoost params:       {xgb_grid.best_params_}")
    return pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)


def main() -> None:
    clean_df, stats = load_and_clean_data(DATA_PATH)
    print("=== Dataset Summary ===")
    print(f"Raw transactions:   {stats['raw_rows']:,}")
    print(f"Clean transactions: {stats['clean_rows']:,}")
    print(f"Date range:         {stats['date_min'].date()} to {stats['date_max'].date()}")
    print(f"Total clean rev:    £{stats['total_revenue']:,.2f}")
    print(f"Unique orders:      {stats['unique_orders']:,}")
    print(f"Unique customers:   {stats['unique_customers']:,}")
    print(f"Line-item cap(99.9):£{stats['outlier_cap']:,.2f}\n")

    eda_insights = generate_eda_charts(clean_df, OUTPUT_DIR)
    print("=== Time-Series Insights ===")
    print(f"Peak revenue month: {eda_insights['peak_month']} (£{eda_insights['peak_month_rev']:,.2f})")
    print(f"Q4 vs Jan-Sep lift: +{eda_insights['q4_lift_pct']:.1f}%")
    print(f"UK revenue share:   {eda_insights['uk_share_pct']:.1f}%\n")

    model_df, feature_cols = build_daily_features(clean_df)
    print(f"Modeling dataset: {len(model_df)} trading days, {len(feature_cols)} features")
    results_df = train_and_evaluate(model_df, feature_cols, OUTPUT_DIR)
    print("\n=== Chronological Holdout Evaluation ===")
    print(results_df.to_string(index=False))
    print(f"\nCharts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
