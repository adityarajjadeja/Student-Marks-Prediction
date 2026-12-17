
import pandas as pd
import joblib
import os

# Load model comparison results
results = pd.read_csv("outputs/best_model_summary.csv")

# Identify the best model
best_model_name = results.loc[
    results["MAE"].idxmin(), "Model"
]

print("Best Model:", best_model_name)

# Load the trained models
models = joblib.load("models/all_trained_models.pkl")

# Select the best model
best_model = models[best_model_name]

# Create models directory if needed
os.makedirs("models", exist_ok=True)

# Save the best model
joblib.dump(best_model, "models/best_model.pkl")

print("Best model saved successfully!")
