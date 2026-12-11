import pandas as pd
import numpy as np

# 1. Load datasets
train = pd.read_csv("forecast_train.csv")
test = pd.read_csv("forecast_test.csv")

train["Datetime"] = pd.to_datetime(train["Datetime"])
test["Datetime"] = pd.to_datetime(test["Datetime"])

target = "Global_active_power"

# 2. Combine train and test chronologically
train["dataset_type"] = "train"
test["dataset_type"] = "test"

data = pd.concat([train, test], ignore_index=True)
data = data.sort_values("Datetime").reset_index(drop=True)

# 3. Create time features
data["hour"] = data["Datetime"].dt.hour
data["day_of_week"] = data["Datetime"].dt.dayofweek
data["month"] = data["Datetime"].dt.month

# Cyclical time encoding
data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

data["day_sin"] = np.sin(2 * np.pi * data["day_of_week"] / 7)
data["day_cos"] = np.cos(2 * np.pi * data["day_of_week"] / 7)

data["month_sin"] = np.sin(2 * np.pi * (data["month"] - 1) / 12)
data["month_cos"] = np.cos(2 * np.pi * (data["month"] - 1) / 12)

# 4. Create Lag Features
data["lag_1"] = data[target].shift(1)
data["lag_2"] = data[target].shift(2)
data["lag_3"] = data[target].shift(3)
data["lag_24"] = data[target].shift(24)

# 5. Rolling Mean using previous 24 hours only
data["rolling_mean_24"] = (
    data[target].shift(1).rolling(window=24).mean()
)

# 6. Define model features
features = [
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3",
    "lag_24", "rolling_mean_24"
]

# 7. Separate training and testing data
train_data = data[data["dataset_type"] == "train"].copy()
test_data = data[data["dataset_type"] == "test"].copy()

# Remove rows with missing lag values from training
train_data = train_data.dropna(subset=features)

# Check testing features
test_data = test_data.dropna(subset=features)

# 8. Save prepared datasets
train_data.to_csv("forecast_features_train.csv", index=False)
test_data.to_csv("forecast_features_test.csv", index=False)

# 9. Display results
print("Feature Engineering Completed!")

print("\nTraining shape:", train_data.shape)
print("Testing shape:", test_data.shape)

print("\nFeatures:")
print(features)

print("\nMissing values in training:")
print(train_data[features].isnull().sum())

print("\nMissing values in testing:")
print(test_data[features].isnull().sum())

print("\nFirst 5 training rows:")
print(train_data[features + [target]].head())

print("\nFiles saved successfully!")