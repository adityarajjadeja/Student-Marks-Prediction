
# PHASE 6: MODEL EVALUATION
# Student Marks Prediction Project

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. LOAD TESTING DATA
# --------------------------------------------------

X_test = pd.read_csv("outputs/X_test_processed.csv")
y_test = pd.read_csv("outputs/y_test.csv").squeeze()

print("Testing data loaded successfully!")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# --------------------------------------------------
# 2. LOAD TRAINED MODELS
# --------------------------------------------------

models = joblib.load("models/all_trained_models.pkl")

print("\nTrained models loaded successfully!")

# --------------------------------------------------
# 3. EVALUATE EACH MODEL
# --------------------------------------------------

results = []

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

# --------------------------------------------------
# 4. DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== MODEL EVALUATION RESULTS ==========")

print(results_df.round(3).to_string(index=False))

# --------------------------------------------------
# 5. IDENTIFY BEST MODEL
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

best_rmse = results_df.iloc[0]["RMSE"]

best_r2 = results_df.iloc[0]["R2 Score"]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print("Best RMSE:", round(best_rmse, 3))

print("Best R2 Score:", round(best_r2, 3))

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/model_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

print("\nCOMPLETED!")
