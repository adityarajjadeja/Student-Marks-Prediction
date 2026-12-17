
# PHASE 7: MODEL COMPARISON AND VISUALIZATION

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------------
# 1. LOAD EVALUATION RESULTS
# --------------------------------------------------

results = pd.read_csv("outputs/model_evaluation_results.csv")

print("Evaluation results loaded successfully!")

print("\nModel Comparison:")
print(results.round(3).to_string(index=False))

# --------------------------------------------------
# 2. CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 3. MAE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="MAE"
)

plt.title("MAE Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("outputs/mae_comparison.png", dpi=300)
plt.show()

# --------------------------------------------------
# 4. RMSE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="RMSE"
)

plt.title("RMSE Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Model")
plt.ylabel("Root Mean Squared Error")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("outputs/rmse_comparison.png", dpi=300)
plt.show()

# --------------------------------------------------
# 5. R2 SCORE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="R2 Score"
)

plt.title("R2 Score Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Model")
plt.ylabel("R2 Score")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("outputs/r2_comparison.png", dpi=300)
plt.show()

# --------------------------------------------------
# 6. COMBINED METRICS COMPARISON
# --------------------------------------------------

comparison = results.set_index("Model")[
    ["MAE", "RMSE", "R2 Score"]
]

comparison.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Overall Model Performance Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Metric Score")
plt.xticks(rotation=15)
plt.legend(title="Evaluation Metrics")

plt.tight_layout()
plt.savefig("outputs/overall_model_comparison.png", dpi=300)
plt.show()

# --------------------------------------------------
# 7. IDENTIFY BEST MODEL
# --------------------------------------------------

best_model = results.loc[results["RMSE"].idxmin()]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model["Model"])
print("MAE:", round(best_model["MAE"], 3))
print("RMSE:", round(best_model["RMSE"], 3))
print("R2 Score:", round(best_model["R2 Score"], 3))

# --------------------------------------------------
# 8. SAVE BEST MODEL INFORMATION
# --------------------------------------------------

best_model.to_frame().T.to_csv(
    "outputs/best_model_summary.csv",
    index=False
)

print("\nAll comparison graphs saved successfully!")

print("\nPHASE 7 COMPLETED!")
