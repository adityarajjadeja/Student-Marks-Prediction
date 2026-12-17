
import pandas as pd

# Load model evaluation results
results = pd.read_csv(
    "outputs/best_model_summary.csv"
)

# Sort models by MAE
results = results.sort_values(by="MAE")

print("\n====================================")
print("       PROJECT PERFORMANCE REPORT")
print("====================================")

print("\nMODEL COMPARISON:")
print(results.to_string(index=False))

# Identify best model
best_model = results.iloc[0]

print("\nBEST MODEL:", best_model["Model"])
print("MAE:", round(best_model["MAE"], 3))
print("RMSE:", round(best_model["RMSE"], 3))
print("R2 SCORE:", round(best_model["R2 Score"], 3))

print("\n====================================")
print("       PROJECT COMPLETED")
print("====================================")
