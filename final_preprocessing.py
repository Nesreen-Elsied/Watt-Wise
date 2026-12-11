"""
Household Power Consumption - Preprocessing

Run:  python preprocessing_final.py

Outputs:
  forecast_train.csv , forecast_test.csv   -> for Forecasting
  anomaly_data.csv                         -> for Anomaly Detection (no scaling)
  figs/*.png                               -> plots
"""
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # save plots as images instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/household_power_consumption.zip"
ZIP_FILE = Path("household_power_consumption.zip")
DATA_FILE = Path("household_power_consumption.txt")
FIGURES_DIR = Path("figs")
FIGURES_DIR.mkdir(exist_ok=True)

MEASUREMENT_COLS = [
    "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]
TARGET_COL = "Global_active_power"
TRAIN_RATIO = 0.80

# True  = forecasting uses past values (lags) -> no data leakage
# False = original structure (other readings from the same hour + hour/day/month)
USE_LAG_FEATURES = True


def print_step(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=130)
    plt.close()


def iqr_outlier_mask(series, k=1.5):
    """Return True for every value that is an outlier according to the IQR rule."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


# ------------------------------------------------------------------
# 1) Load data
# ------------------------------------------------------------------
print_step("1) Loading data")
if not DATA_FILE.exists():
    if ZIP_FILE.exists():
        ZIP_FILE.unlink()
    print("Downloading dataset... please wait")
    urllib.request.urlretrieve(DATA_URL, ZIP_FILE)
    with zipfile.ZipFile(ZIP_FILE) as zf:
        zf.extractall(".")

raw_df = pd.read_csv(DATA_FILE, sep=";", na_values=["?", "nan", "NaN", ""], low_memory=False)
print("Raw shape:", raw_df.shape)
print("\nFirst 5 rows:\n", raw_df.head())
print("\nColumn types:\n", raw_df.dtypes)
print("\nNull values in raw data:\n", raw_df.isna().sum())
print("\nTotal rows with at least one null:", raw_df.isna().any(axis=1).sum())

# ------------------------------------------------------------------
# 2) Basic cleaning: datetime, types, duplicates, sorting
# ------------------------------------------------------------------
print_step("2) Basic cleaning")
raw_df["Datetime"] = pd.to_datetime(
    raw_df["Date"].astype(str).str.strip() + " " + raw_df["Time"].astype(str).str.strip(),
    format="%d/%m/%Y %H:%M:%S", errors="coerce",
)
for col in MEASUREMENT_COLS:
    raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

print("Rows with invalid datetime:", raw_df["Datetime"].isna().sum())
minute_df = raw_df.dropna(subset=["Datetime"]).sort_values("Datetime")
print("Duplicate timestamps:", minute_df["Datetime"].duplicated().sum())
minute_df = minute_df.drop_duplicates(subset="Datetime").set_index("Datetime")[MEASUREMENT_COLS]
print("Date range:", minute_df.index.min(), "->", minute_df.index.max())

# ------------------------------------------------------------------
# 3) Missing values (minute level)
# ------------------------------------------------------------------
print_step("3) Missing values (minute level)")
missing_summary = pd.DataFrame({
    "n_missing": minute_df.isna().sum(),
    "pct_missing": (minute_df.isna().mean() * 100).round(3),
})
print(missing_summary)

is_missing = minute_df[TARGET_COL].isna()
group_id = (is_missing != is_missing.shift()).cumsum()
gap_lengths = is_missing.groupby(group_id).sum()
gap_lengths = gap_lengths[gap_lengths > 0]
print(f"\nNumber of gaps: {len(gap_lengths)} | longest gap: {int(gap_lengths.max())} minutes")

plt.figure(figsize=(8, 4))
missing_summary["pct_missing"].plot.bar(color="#d62728")
plt.ylabel("% missing")
plt.title("Missing values per feature")
save_figure("01_missing_per_feature")

# ------------------------------------------------------------------
# 4) Hourly aggregation (mean) and dropping empty hours
# ------------------------------------------------------------------
print_step("4) Hourly aggregation")
hourly_all = minute_df.resample("h").mean()
hourly_df = hourly_all.dropna(subset=MEASUREMENT_COLS).copy()
print("Hourly slots:", len(hourly_all), "| hours dropped (no data):", len(hourly_all) - len(hourly_df))
print("Hourly rows kept:", len(hourly_df), "(reference value: 34168)")

# ------------------------------------------------------------------
# 5) Impossible values + outliers
# ------------------------------------------------------------------
print_step("5) Impossible values & outliers")
is_impossible = (
    (hourly_df[MEASUREMENT_COLS] < 0).any(axis=1)
    | (hourly_df["Voltage"] < 180)
    | (hourly_df["Voltage"] > 270)
)
print("Impossible rows (negative / voltage outside 180-270):", int(is_impossible.sum()))
hourly_df = hourly_df[~is_impossible]
print("\nNull values after hourly cleaning:\n", hourly_df.isna().sum())

# Energy not measured by the sub-meters (Wh per minute)
hourly_df["Sub_metering_remainder"] = (
    hourly_df[TARGET_COL] * 1000 / 60
    - hourly_df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
)
ALL_COLS = MEASUREMENT_COLS + ["Sub_metering_remainder"]

outlier_report = pd.DataFrame({
    "min": hourly_df[ALL_COLS].min(),
    "max": hourly_df[ALL_COLS].max(),
    "n_outliers_IQR": {c: int(iqr_outlier_mask(hourly_df[c]).sum()) for c in ALL_COLS},
    "pct_outliers_IQR": {c: round(iqr_outlier_mask(hourly_df[c]).mean() * 100, 2) for c in ALL_COLS},
})
print(outlier_report)
print("\nNote: outliers are NOT removed. High values in the Sub_meterings are normal")
print("(appliances switching on and off), and in Anomaly Detection they are exactly what we want to find.")

# Plots: distributions, boxplots, time series, correlation, seasonality
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), ALL_COLS):
    sns.histplot(hourly_df[col], bins=50, kde=True, ax=ax)
    ax.set_title(col, fontsize=9)
save_figure("02_distributions")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.ravel(), ALL_COLS):
    sns.boxplot(
        y=hourly_df[col], ax=ax, color="#9ecae1", width=0.4,
        flierprops=dict(marker="o", markerfacecolor="#d62728", markeredgecolor="#d62728",
                        markersize=3, alpha=0.6),
    )
    ax.set_title(f"{col}\n{int(iqr_outlier_mask(hourly_df[col]).sum())} outliers", fontsize=9)
    ax.set_ylabel("")
save_figure("03_outliers_boxplots")

fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for ax, col in zip(axes, [TARGET_COL, "Voltage", "Global_intensity"]):
    mask = iqr_outlier_mask(hourly_df[col])
    ax.plot(hourly_df.index, hourly_df[col], lw=0.35, color="gray")
    ax.scatter(hourly_df.index[mask], hourly_df[col][mask], s=5, color="#d62728", zorder=3)
    ax.set_ylabel(col)
save_figure("04_outliers_timeseries")

plt.figure(figsize=(8, 6))
sns.heatmap(hourly_df[ALL_COLS].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
save_figure("05_correlation")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.lineplot(x=hourly_df.index.hour, y=hourly_df[TARGET_COL], ax=axes[0])
axes[0].set_title("By hour")
sns.barplot(x=hourly_df.index.dayofweek, y=hourly_df[TARGET_COL], ax=axes[1])
axes[1].set_title("By day of week (0=Mon)")
sns.barplot(x=hourly_df.index.month, y=hourly_df[TARGET_COL], ax=axes[2])
axes[2].set_title("By month")
save_figure("06_seasonality")

# ------------------------------------------------------------------
# 6) Forecasting dataset
# ------------------------------------------------------------------
print_step("6) Forecasting dataset")
if USE_LAG_FEATURES:
    # Regular hourly grid so that the lags point to the correct hours
    regular_df = hourly_df.reindex(pd.date_range(hourly_df.index.min(), hourly_df.index.max(), freq="h"))
    forecast_df = pd.DataFrame(index=regular_df.index)
    forecast_df[TARGET_COL] = regular_df[TARGET_COL]
    for lag in (1, 2, 3, 24, 48, 168):
        forecast_df[f"lag_{lag}"] = regular_df[TARGET_COL].shift(lag)
    forecast_df["roll_mean_24"] = regular_df[TARGET_COL].shift(1).rolling(24, min_periods=12).mean()
    forecast_df["roll_std_24"] = regular_df[TARGET_COL].shift(1).rolling(24, min_periods=12).std()
    forecast_df["roll_mean_168"] = regular_df[TARGET_COL].shift(1).rolling(168, min_periods=84).mean()
    forecast_df["voltage_lag_1"] = regular_df["Voltage"].shift(1)

    hour = forecast_df.index.hour
    day = forecast_df.index.dayofweek
    month = forecast_df.index.month
    forecast_df["hour_sin"], forecast_df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    forecast_df["dow_sin"], forecast_df["dow_cos"] = np.sin(2 * np.pi * day / 7), np.cos(2 * np.pi * day / 7)
    forecast_df["month_sin"], forecast_df["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    forecast_df["is_weekend"] = (day >= 5).astype(int)
    forecast_df = forecast_df.dropna()
else:
    forecast_df = hourly_df[ALL_COLS].copy()
    forecast_df["hour"] = hourly_df.index.hour
    forecast_df["day_of_week"] = hourly_df.index.dayofweek
    forecast_df["month"] = hourly_df.index.month

X = forecast_df.drop(columns=[TARGET_COL])
y = forecast_df[TARGET_COL]

# Chronological split (no shuffle); the scaler is fitted on the training set only
split_idx = int(len(forecast_df) * TRAIN_RATIO)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

forecast_scaler = StandardScaler().fit(X_train)
X_train_scaled = pd.DataFrame(forecast_scaler.transform(X_train), columns=X.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(forecast_scaler.transform(X_test), columns=X.columns, index=X_test.index)

pd.concat([X_train_scaled, y_train], axis=1).to_csv("forecast_train.csv")
pd.concat([X_test_scaled, y_test], axis=1).to_csv("forecast_test.csv")
print("Train:", X_train_scaled.shape, X_train.index.min(), "->", X_train.index.max())
print("Test :", X_test_scaled.shape, X_test.index.min(), "->", X_test.index.max())

# ------------------------------------------------------------------
# 7) Anomaly dataset (no scaler, outliers are kept)
# ------------------------------------------------------------------
print_step("7) Anomaly dataset")
anomaly_df = hourly_df[ALL_COLS].copy()
anomaly_df["hour_sin"] = np.sin(2 * np.pi * anomaly_df.index.hour / 24)
anomaly_df["hour_cos"] = np.cos(2 * np.pi * anomaly_df.index.hour / 24)
anomaly_df["is_weekend"] = (anomaly_df.index.dayofweek >= 5).astype(int)
anomaly_df.to_csv("anomaly_data.csv")
print("anomaly_data:", anomaly_df.shape)

# ------------------------------------------------------------------
# 8) Final checks
# ------------------------------------------------------------------
print_step("8) Final checks")
for name, data in [("forecast_train", X_train_scaled), ("forecast_test", X_test_scaled), ("anomaly_data", anomaly_df)]:
    print(f"{name:15s} NaN={int(data.isna().sum().sum())}  inf={int(np.isinf(data).sum().sum())}  shape={data.shape}")
print("\nDONE. Output files are in the current folder, plots are in the figs/ folder.")