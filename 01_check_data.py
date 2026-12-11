import pandas as pd
import os

# 1. Load training and testing datasets
train_path = "forecast_train.csv"
test_path = "forecast_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 2. Convert Datetime column
train_df["Datetime"] = pd.to_datetime(train_df["Datetime"])
test_df["Datetime"] = pd.to_datetime(test_df["Datetime"])

# 3. Display dataset information
print("========== TRAIN DATA ==========")
print("Shape:", train_df.shape)
print("Columns:", train_df.columns.tolist())
print(train_df.head())

print("\n========== TEST DATA ==========")
print("Shape:", test_df.shape)
print(test_df.head())

# 4. Check missing values
print("\n========== MISSING VALUES ==========")
print("Train missing values:")
print(train_df.isnull().sum())

print("\nTest missing values:")
print(test_df.isnull().sum())

# 5. Check duplicated records
print("\n========== DUPLICATES ==========")
print("Train duplicates:", train_df.duplicated().sum())
print("Test duplicates:", test_df.duplicated().sum())

# 6. Check chronological order
print("\n========== DATE RANGE ==========")
print("Train:", train_df["Datetime"].min(),
      "to", train_df["Datetime"].max())

print("Test:", test_df["Datetime"].min(),
      "to", test_df["Datetime"].max())

# 7. Check target
target = "Global_active_power"

print("\n========== TARGET STATISTICS ==========")
print(train_df[target].describe())

print("\nData inspection completed successfully!")