
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================
# 1. Load Prepared Datasets
# =====================================

train_data = pd.read_csv("forecast_features_train.csv")
test_data = pd.read_csv("forecast_features_test.csv")

target = "Global_active_power"

features = [
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3",
    "lag_24", "rolling_mean_24"
]

X = train_data[features]
y = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("Training data:", X.shape)
print("Testing data:", X_test.shape)


# =====================================
# 2. Time-Based Validation Split
# =====================================

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_val = X.iloc[split_index:]
y_val = y.iloc[split_index:]

print("\nTraining size:", len(X_train))
print("Validation size:", len(X_val))


# =====================================
# 3. Define Hyperparameter Configurations
# =====================================

configs = [

    {
        "n_estimators": 300,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },

    {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },

    {
        "n_estimators": 500,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9
    },

    {
        "n_estimators": 700,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9
    }
]


# =====================================
# 4. Train and Evaluate Configurations
# =====================================

print("\nStarting XGBoost Hyperparameter Tuning...")

tuning_results = []

best_mae = float("inf")
best_config = None

for i, params in enumerate(configs, start=1):

    print(f"\nTraining Configuration {i}/4...")

    model = XGBRegressor(

        **params,

        objective="reg:squarederror",

        eval_metric="rmse",

        tree_method="hist",

        random_state=42,

        n_jobs=-1
    )

    model.fit(X_train, y_train)

    val_predictions = model.predict(X_val)

    mae = mean_absolute_error(
        y_val, val_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_val, val_predictions)
    )

    r2 = r2_score(
        y_val, val_predictions
    )

    tuning_results.append({

        "Configuration": i,

        "MAE": mae,

        "RMSE": rmse,

        "R2": r2

    })

    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2:", round(r2, 6))

    if mae < best_mae:

        best_mae = mae

        best_config = params.copy()


# =====================================
# 5. Display Tuning Results
# =====================================

tuning_df = pd.DataFrame(tuning_results)

print("\n========== XGBOOST TUNING RESULTS ==========")

print(tuning_df.to_string(index=False))

tuning_df.to_csv(
    "xgboost_tuning_results.csv",
    index=False
)


# =====================================
# 6. Display Best Configuration
# =====================================

print("\n========== BEST CONFIGURATION ==========")

print(best_config)

print("\nBest Validation MAE:", best_mae)


# =====================================
# 7. Retrain Best Model on Full Training Data
# =====================================

print("\nRetraining Best XGBoost Model on Full Training Data...")

best_model = XGBRegressor(

    **best_config,

    objective="reg:squarederror",

    eval_metric="rmse",

    tree_method="hist",

    random_state=42,

    n_jobs=-1
)

best_model.fit(X, y)

print("\nBest XGBoost Model Training Completed!")


# =====================================
# 8. Make Predictions
# =====================================

print("\nMaking Test Predictions...")

predictions = best_model.predict(X_test)


# =====================================
# 9. Evaluate XGBoost
# =====================================

xgb_mae = mean_absolute_error(
    y_test, predictions
)

xgb_rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

xgb_r2 = r2_score(
    y_test, predictions
)

print("\n========== XGBOOST PERFORMANCE ==========")

print("MAE:", xgb_mae)

print("RMSE:", xgb_rmse)

print("R2:", xgb_r2)


# =====================================
# 10. Calculate Baseline
# =====================================

baseline_predictions = test_data["lag_1"]

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test, baseline_predictions
)

print("\n========== BASELINE PERFORMANCE ==========")

print("MAE:", baseline_mae)

print("RMSE:", baseline_rmse)

print("R2:", baseline_r2)


# =====================================
# 11. Compare Baseline and XGBoost
# =====================================

results = pd.DataFrame({

    "Model": [
        "Baseline",
        "XGBoost"
    ],

    "MAE": [
        baseline_mae,
        xgb_mae
    ],

    "RMSE": [
        baseline_rmse,
        xgb_rmse
    ],

    "R2": [
        baseline_r2,
        xgb_r2
    ]

})

print("\n========== MODEL COMPARISON ==========")

print(results.to_string(index=False))

results.to_csv(
    "xgboost_model_comparison.csv",
    index=False
)


# =====================================
# 12. Save Predictions
# =====================================

prediction_results = pd.DataFrame({

    "Datetime": test_data["Datetime"],

    "Actual": y_test.values,

    "Baseline_Prediction": baseline_predictions.values,

    "XGBoost_Prediction": predictions

})

prediction_results.to_csv(
    "xgboost_predictions.csv",
    index=False
)

print("\nPredictions Saved Successfully!")


# =====================================
# 13. Save Best Configuration
# =====================================

best_config_df = pd.DataFrame(
    [best_config]
)

best_config_df.to_csv(
    "xgboost_best_parameters.csv",
    index=False
)


# =====================================
# 14. Save Trained Model
# =====================================

joblib.dump(
    best_model,
    "xgboost_tuned_model.pkl"
)

print("\nXGBoost Model Saved Successfully!")


# =====================================
# 15. Plot Actual vs Predicted
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    y_test.iloc[:200].values,
    label="Actual Consumption"
)

plt.plot(
    predictions[:200],
    label="XGBoost Prediction"
)

plt.title("XGBoost - Actual vs Predicted Consumption")

plt.xlabel("Time (Hours)")

plt.ylabel("Global Active Power (kW)")

plt.legend()

plt.tight_layout()

plt.savefig(
    "xgboost_forecast.png",
    dpi=300
)

plt.show()


# =====================================
# 16. Compare Model Performance
# =====================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = ["MAE", "RMSE", "R2"]

for i, metric in enumerate(metrics):

    axes[i].bar(
        results["Model"],
        results[metric]
    )

    axes[i].set_title(metric)

plt.tight_layout()

plt.savefig(
    "xgboost_performance_comparison.png",
    dpi=300
)

plt.show()


# =====================================
# 17. Feature Importance
# =====================================

importance = pd.DataFrame({

    "Feature": features,

    "Importance": best_model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== XGBOOST FEATURE IMPORTANCE ==========")

print(importance.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()

plt.title("XGBoost Feature Importance")

plt.xlabel("Importance")

plt.tight_layout()

plt.savefig(
    "xgboost_feature_importance.png",
    dpi=300
)

plt.show()


# =====================================
# 18. Final Results
# =====================================

print("\n=====================================")

print("ALL TASKS COMPLETED SUCCESSFULLY!")

print("Best XGBoost Model Saved.")

print("Best Parameters Saved.")

print("Predictions Saved.")

print("Tuning Results Saved.")

print("Model Comparison Saved.")

print("Feature Importance Saved.")

print("=====================================")


