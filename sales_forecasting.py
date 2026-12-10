import os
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

DATA_FILE = "online_retail_II.csv"
OUT_DIR = "outputs"

# Non-product ledger/fee codes in the dataset
BAD_CODES = {
    "POST", "DOT", "M", "BANK CHARGES", "AMAZONFEE",
    "B", "D", "CRUK", "ADJUST", "ADJUST2", "S", "TEST001", "TEST002"
}


def load_data(filepath):
    df = pd.read_csv(filepath)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    raw_count = len(df)

    # Drop cancellations ('C...'), non-positive qty/price, non-product codes, and partial Dec 2011
    clean = df[
        (~df["Invoice"].astype(str).str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & (~df["StockCode"].astype(str).isin(BAD_CODES))
        & (df["InvoiceDate"] < "2011-12-01")
    ].copy()
    clean["Revenue"] = clean["Quantity"] * clean["Price"]

    # Filter out extreme top 0.1% B2B line-item spikes so models learn regular demand
    cap = clean["Revenue"].quantile(0.999)
    clean = clean[clean["Revenue"] <= cap].copy()

    print(f"Raw rows: {raw_count:,} | Clean rows: {len(clean):,}")
    print(f"Date range: {clean['InvoiceDate'].min().date()} to {clean['InvoiceDate'].max().date()}")
    print(f"Total clean revenue: £{clean['Revenue'].sum():,.2f} | Orders: {clean['Invoice'].nunique():,} | Customers: {clean['Customer ID'].nunique():,}")
    print(f"99.9th percentile line-item cap: £{cap:,.2f}\n")
    return clean


def plot_eda(clean_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Monthly revenue & order volume
    monthly = clean_df.set_index("InvoiceDate").resample("ME").agg(
        Revenue=("Revenue", "sum"),
        Orders=("Invoice", "nunique")
    )

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(monthly.index, monthly["Revenue"] / 1e3, marker="o", color="#1f77b4", linewidth=2.2)
    ax1.set_ylabel("Monthly Revenue (£ Thousands)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_title("Monthly E-commerce Revenue & Order Volume (Dec 2009 - Nov 2011)", fontweight="bold")

    ax2 = ax1.twinx()
    ax2.bar(monthly.index, monthly["Orders"], width=18, alpha=0.22, color="#ff7f0e")
    ax2.set_ylabel("Monthly Orders", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_monthly_revenue_trend.png"), dpi=150)
    plt.close(fig)

    # Day-of-week pattern & top 5 countries (store is closed on Saturdays)
    daily_rev = clean_df.groupby(clean_df["InvoiceDate"].dt.floor("D"))["Revenue"].sum().reset_index()
    daily_rev["Day"] = daily_rev["InvoiceDate"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Sunday"]
    dow_avg = daily_rev.groupby("Day")["Revenue"].mean().reindex(day_order)

    top_countries = clean_df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(5)
    uk_share = top_countries.iloc[0] / clean_df["Revenue"].sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(x=dow_avg.index, y=dow_avg.values / 1e3, ax=axes[0], color="#2b8cbe")
    axes[0].set_title("Average Daily Revenue by Day of Week", fontweight="bold")
    axes[0].set_ylabel("Avg Daily Revenue (£K)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(x=top_countries.values / 1e6, y=top_countries.index, ax=axes[1], color="#31a354")
    axes[1].set_title("Top 5 Markets by Total Revenue", fontweight="bold")
    axes[1].set_xlabel("Total Revenue (£ Millions)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_seasonality_and_top_markets.png"), dpi=150)
    plt.close(fig)

    q4_avg = monthly[monthly.index.month.isin([10, 11, 12])]["Revenue"].mean()
    non_q4_avg = monthly[~monthly.index.month.isin([10, 11, 12])]["Revenue"].mean()
    print(f"Peak month: {monthly['Revenue'].idxmax().strftime('%Y-%m')} (£{monthly['Revenue'].max():,.2f})")
    print(f"Q4 vs Jan-Sep lift: +{(q4_avg / non_q4_avg - 1) * 100:.1f}%")
    print(f"UK revenue share: {uk_share:.1f}%\n")


def make_features(clean_df):
    daily = clean_df.groupby(clean_df["InvoiceDate"].dt.floor("D")).agg(
        Revenue=("Revenue", "sum"),
        Orders=("Invoice", "nunique"),
        Units=("Quantity", "sum"),
        Customers=("Customer ID", "nunique"),
    ).reset_index().rename(columns={"InvoiceDate": "Date"}).sort_values("Date").reset_index(drop=True)

    # Non-overlapping 6-trading-day (1 week) ahead average daily revenue
    daily["Target_NextWeek"] = daily["Revenue"].rolling(6).mean().shift(-6)

    # Calendar + cyclical day-of-year features
    daily["DayOfWeek"] = daily["Date"].dt.dayofweek
    daily["Month"] = daily["Date"].dt.month
    daily["Quarter"] = daily["Date"].dt.quarter
    daily["WeekOfYear"] = daily["Date"].dt.isocalendar().week.astype(int)
    daily["Is_Q4"] = daily["Month"].isin([10, 11, 12]).astype(int)

    doy = daily["Date"].dt.dayofyear
    daily["Sin_DOY"] = np.sin(2 * np.pi * doy / 365.25)
    daily["Cos_DOY"] = np.cos(2 * np.pi * doy / 365.25)

    # Rolling demand, EWM, and momentum (using only data up to day t)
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
    drop_cols = {"Date", "Revenue", "Orders", "Units", "Customers", "Target_NextWeek"}
    feature_cols = [c for c in model_df.columns if c not in drop_cols]
    return model_df, feature_cols


def evaluate_models(model_df, feature_cols, out_dir):
    # Chronological 80/20 split (keeps Q4 2010 in training so trees see holiday peaks)
    split = int(len(model_df) * 0.8)
    X_train, X_test = model_df[feature_cols].iloc[:split], model_df[feature_cols].iloc[split:]
    y_train, y_test = model_df["Target_NextWeek"].iloc[:split], model_df["Target_NextWeek"].iloc[split:]
    test_dates = model_df["Date"].iloc[split:]

    tscv = TimeSeriesSplit(n_splits=5)

    lr = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    lr.fit(X_train, y_train)

    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid={"max_depth": [3, 4, 5, 6], "min_samples_leaf": [5, 8, 12, 16]},
        cv=tscv,
        scoring="r2",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)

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

    print("Best Decision Tree:", dt_grid.best_params_)
    print("Best XGBoost:      ", xgb_grid.best_params_)

    models = {
        "Linear Regression": lr,
        "Decision Tree (Tuned)": dt_grid.best_estimator_,
        "XGBoost (Tuned)": xgb_grid.best_estimator_,
    }

    rows = []
    preds = {}
    for name, m in models.items():
        p = m.predict(X_test)
        preds[name] = p
        rows.append({
            "Model": name,
            "R2": r2_score(y_test, p),
            "MAE": mean_absolute_error(y_test, p),
            "RMSE": root_mean_squared_error(y_test, p),
            "MAPE": mean_absolute_percentage_error(y_test, p) * 100,
        })

    # Forecast comparison plot
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(test_dates, y_test / 1e3, label="Actual Next-Week Avg Daily Revenue", color="black", linewidth=2.4)
    styles = {
        "Linear Regression": ("#1f77b4", "--"),
        "Decision Tree (Tuned)": ("#ff7f0e", ":"),
        "XGBoost (Tuned)": ("#2ca02c", "-."),
    }
    for name, p in preds.items():
        color, ls = styles[name]
        ax.plot(test_dates, p / 1e3, label=name, color=color, linestyle=ls, linewidth=1.8)
    ax.set_title("Chronological Test Set: Next-Week Daily Revenue Forecast", fontweight="bold")
    ax.set_ylabel("Avg Daily Revenue (£ Thousands)")
    ax.set_xlabel("Forecast Origin Date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "03_model_comparison_forecast.png"), dpi=150)
    plt.close(fig)

    # Top 12 XGBoost feature importances
    imp = pd.Series(xgb_grid.best_estimator_.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=imp.values, y=imp.index, ax=ax, color="#2ca02c")
    ax.set_title("Top 12 Feature Importances (Tuned XGBoost)", fontweight="bold")
    ax.set_xlabel("Gain Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "04_feature_importance.png"), dpi=150)
    plt.close(fig)

    results_df = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    print("\nHoldout Set Results:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    clean_df = load_data(DATA_FILE)
    plot_eda(clean_df, OUT_DIR)
    model_df, feature_cols = make_features(clean_df)
    print(f"Modeling rows: {len(model_df)} trading days | Features: {len(feature_cols)}")
    evaluate_models(model_df, feature_cols, OUT_DIR)
