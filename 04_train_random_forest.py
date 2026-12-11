
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit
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

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# =====================================
# 2. Define Hyperparameters
# =====================================

param_grid = {

    "n_estimators": [100, 200, 300],

    "max_depth": [10, 15, 20, None],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 3],

    "max_features": [1.0, 0.8, "sqrt"],

    "max_samples": [0.8, 0.9, None],

    "bootstrap": [True]
}


# =====================================
# 3. Build Random Forest Model
# =====================================

rf_model = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)


# =====================================
# 4. Time Series Cross Validation
# =====================================

tscv = TimeSeriesSplit(n_splits=2)


# =====================================
# 5. Hyperparameter Tuning
# =====================================

print("\nStarting Random Forest Tuning...")

random_search = RandomizedSearchCV(

    estimator=rf_model,

    param_distributions=param_grid,

    n_iter=5,

    scoring="neg_root_mean_squared_error",

    cv=tscv,

    verbose=2,

    random_state=42,

    n_jobs=-1,

    refit=True
)

random_search.fit(X_train, y_train)


# =====================================
# 6. Get Best Model
# =====================================

best_model = random_search.best_estimator_

best_model.set_params(n_jobs=-1)

print("\n========== BEST PARAMETERS ==========")

print(random_search.best_params_)

print("\nBest Cross Validation RMSE:")

print(-random_search.best_score_)


# =====================================
# 7. Make Predictions
# =====================================

print("\nMaking Predictions...")

predictions = best_model.predict(X_test)


# =====================================
# 8. Evaluate Random Forest
# =====================================

rf_mae = mean_absolute_error(
    y_test, predictions
)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

rf_r2 = r2_score(
    y_test, predictions
)

print("\n========== OPTIMIZED RANDOM FOREST ==========")

print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2:", rf_r2)


# =====================================
# 9. Load Previous XGBoost Results
# =====================================

xgb_results = pd.read_csv("xgboost_predictions.csv")

if len(xgb_results) != len(y_test):
    raise ValueError(
        "XGBoost predictions and test data have different lengths!"
    )

if "Datetime" in xgb_results.columns:

    if not xgb_results["Datetime"].reset_index(drop=True).equals(
        test_data["Datetime"].reset_index(drop=True)
    ):

        raise ValueError(
            "XGBoost and test data timestamps are not aligned!"
        )

xgb_predictions = xgb_results["XGBoost_Prediction"]

xgb_mae = mean_absolute_error(
    y_test, xgb_predictions
)

xgb_rmse = np.sqrt(
    mean_squared_error(y_test, xgb_predictions)
)

xgb_r2 = r2_score(
    y_test, xgb_predictions
)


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


# =====================================
# 11. Compare All Models
# =====================================

results = pd.DataFrame({

    "Model": [
        "Baseline",
        "XGBoost",
        "Random Forest"
    ],

    "MAE": [
        baseline_mae,
        xgb_mae,
        rf_mae
    ],

    "RMSE": [
        baseline_rmse,
        xgb_rmse,
        rf_rmse
    ],

    "R2": [
        baseline_r2,
        xgb_r2,
        rf_r2
    ]

})

print("\n========== FINAL MODEL COMPARISON ==========")

print(results.to_string(index=False))

results.to_csv(
    "model_comparison.csv",
    index=False
)


# =====================================
# 12. Save Optimized Model
# =====================================

joblib.dump(
    best_model,
    "optimized_random_forest_model.pkl"
)

print("\nOptimized Model Saved Successfully!")


# =====================================
# 13. Save Predictions
# =====================================

prediction_results = pd.DataFrame({

    "Datetime": test_data["Datetime"],

    "Actual": y_test.values,

    "Random_Forest_Prediction": predictions

})

prediction_results.to_csv(
    "random_forest_predictions.csv",
    index=False
)


# =====================================
# 14. Save Best Parameters
# =====================================

pd.DataFrame(
    [random_search.best_params_]
).to_csv(
    "random_forest_best_parameters.csv",
    index=False
)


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
    label="Random Forest Prediction"
)

plt.title("Optimized Random Forest - Actual vs Predicted")

plt.xlabel("Time (Hours)")

plt.ylabel("Global Active Power (kW)")

plt.legend()

plt.tight_layout()

plt.savefig(
    "optimized_random_forest_forecast.png",
    dpi=300
)

plt.show()


# =====================================
# 16. Compare Model Performance
# =====================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrics = ["MAE", "RMSE", "R2"]

for i, metric in enumerate(metrics):

    axes[i].bar(
        results["Model"],
        results[metric]
    )

    axes[i].set_title(metric)

    axes[i].tick_params(
        axis="x",
        rotation=25
    )

plt.tight_layout()

plt.savefig(
    "model_performance_comparison.png",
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

print("\n========== FEATURE IMPORTANCE ==========")

print(importance.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()

plt.title("Random Forest Feature Importance")

plt.xlabel("Importance")

plt.tight_layout()

plt.savefig(
    "random_forest_feature_importance.png",
    dpi=300
)

plt.show()


# =====================================
# 18. Final Results
# =====================================

print("\n=====================================")

print("ALL TASKS COMPLETED SUCCESSFULLY!")

print("Optimized Random Forest Model Saved.")

print("Predictions Saved.")

print("Model Comparison Saved.")

print("Feature Importance Saved.")

print("=====================================")

