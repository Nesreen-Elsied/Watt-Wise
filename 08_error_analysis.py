
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. Load Test Data
# =====================================

print("\nLoading Test Data...")

test_data = pd.read_csv("forecast_features_test.csv")

target = "Global_active_power"

# =====================================
# 2. Load Optimized Models
# =====================================

print("\nLoading Optimized Models...")

xgb_model = joblib.load("xgboost_model.pkl")
rf_model = joblib.load("random_forest_model.pkl")

# =====================================
# 3. Select Features
# =====================================

if hasattr(xgb_model, "feature_names_in_"):
    features = list(xgb_model.feature_names_in_)

elif hasattr(rf_model, "feature_names_in_"):
    features = list(rf_model.feature_names_in_)

else:
    raise ValueError(
        "Cannot retrieve feature names from saved models."
    )

if hasattr(rf_model, "feature_names_in_"):
    rf_features = list(rf_model.feature_names_in_)

    if features != rf_features:
        raise ValueError(
            "XGBoost and Random Forest use different features!"
        )

X_test = test_data[features]
y_test = test_data[target]

print("Test Data Shape:", X_test.shape)

# =====================================
# 4. Generate Predictions
# =====================================

print("\nGenerating Predictions...")

xgb_predictions = xgb_model.predict(X_test)
rf_predictions = rf_model.predict(X_test)

# =====================================
# 5. Create Predictions DataFrame
# =====================================

df = pd.DataFrame({
    "Actual": y_test.values,
    "Tuned XGBoost": xgb_predictions,
    "Tuned Random Forest": rf_predictions
})

df.to_csv(
    "final_model_predictions.csv",
    index=False
)

print("\nFinal Predictions Saved Successfully!")

# =====================================
# 6. Calculate Errors
# =====================================

models = [
    "Tuned XGBoost",
    "Tuned Random Forest"
]

for model in models:

    df[f"{model}_Error"] = (
        df["Actual"] - df[model]
    )

    df[f"{model}_Absolute_Error"] = abs(
        df[f"{model}_Error"]
    )

# =====================================
# 7. Evaluation Metrics
# =====================================

results = []

for model in models:

    actual = df["Actual"]
    predicted = df[model]

    results.append({
        "Model": model,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    })

results_df = pd.DataFrame(results)

print("\n========== MODEL ERROR ANALYSIS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "final_error_analysis_summary.csv",
    index=False
)

# =====================================
# 8. Error by Consumption Level
# =====================================

df["Consumption_Level"] = pd.qcut(
    df["Actual"],
    q=3,
    labels=["Low", "Medium", "High"],
    duplicates="drop"
)

level_results = []

for level, group in df.groupby(
    "Consumption_Level",
    observed=True
):

    for model in models:

        level_results.append({
            "Consumption Level": level,
            "Model": model,
            "MAE": mean_absolute_error(
                group["Actual"],
                group[model]
            )
        })

level_df = pd.DataFrame(level_results)

print("\n========== ERROR BY CONSUMPTION LEVEL ==========")
print(level_df.to_string(index=False))

level_df.to_csv(
    "final_error_by_consumption_level.csv",
    index=False
)

# =====================================
# 9. Save Detailed Predictions
# =====================================

df.to_csv(
    "final_error_analysis_predictions.csv",
    index=False
)

# =====================================
# 10. Actual vs Predicted
# =====================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["Actual"].values[:200],
    label="Actual"
)

for model in models:

    plt.plot(
        df[model].values[:200],
        label=model
    )

plt.title("Actual vs Predicted Consumption")
plt.xlabel("Time (Hours)")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.tight_layout()

plt.savefig("final_actual_vs_predicted.png")
plt.show()

# =====================================
# 11. Absolute Error Distribution
# =====================================

plt.figure(figsize=(10, 5))

for model in models:

    plt.hist(
        df[f"{model}_Absolute_Error"],
        bins=30,
        alpha=0.5,
        label=model
    )

plt.title("Prediction Error Distribution")
plt.xlabel("Absolute Error")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig("final_error_distribution.png")
plt.show()

# =====================================
# 12. Residual Distribution
# =====================================

plt.figure(figsize=(10, 5))

for model in models:

    plt.hist(
        df[f"{model}_Error"],
        bins=40,
        alpha=0.5,
        label=model
    )

plt.axvline(0, linestyle="--")

plt.title("Residual Distribution")
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig("final_residual_distribution.png")
plt.show()

# =====================================
# 13. Residuals Over Time
# =====================================

plt.figure(figsize=(14, 5))

for model in models:

    plt.plot(
        df[f"{model}_Error"].values[:500],
        label=model,
        alpha=0.7
    )

plt.axhline(0, linestyle="--")

plt.title("Residuals Over Time")
plt.xlabel("Time (Hours)")
plt.ylabel("Residual Error")
plt.legend()
plt.tight_layout()

plt.savefig("final_residuals_over_time.png")
plt.show()

# =====================================
# 14. Final Summary
# =====================================

print("\n========== FINAL SUMMARY ==========")

best_model = results_df.loc[
    results_df["RMSE"].idxmin(),
    "Model"
]

print("Best Model based on RMSE:", best_model)

print("\nGenerated Files:")
print("- final_model_predictions.csv")
print("- final_error_analysis_summary.csv")
print("- final_error_by_consumption_level.csv")
print("- final_error_analysis_predictions.csv")
print("- final_actual_vs_predicted.png")
print("- final_error_distribution.png")
print("- final_residual_distribution.png")
print("- final_residuals_over_time.png")

print("\nError Analysis Completed Successfully!")

