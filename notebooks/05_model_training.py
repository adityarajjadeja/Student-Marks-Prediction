
# PHASE 5: MACHINE LEARNING MODEL TRAINING
# Student Marks Prediction Project

import pandas as pd
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

# --------------------------------------------------
# 1. LOAD PROCESSED TRAINING DATA
# --------------------------------------------------

X_train = pd.read_csv("outputs/X_train_processed.csv")
y_train = pd.read_csv("outputs/y_train.csv").squeeze()

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# --------------------------------------------------
# 2. CREATE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
}

# --------------------------------------------------
# 3. TRAIN ALL MODELS
# --------------------------------------------------

trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    trained_models[name] = model

    print(f"{name} trained successfully!")

# --------------------------------------------------
# 4. SAVE TRAINED MODELS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

for name, model in trained_models.items():

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        f"models/{filename}"
    )

    print(f"Saved: models/{filename}")

# Save all models together as well
joblib.dump(
    trained_models,
    "models/all_trained_models.pkl"
)

print("\nAll models saved successfully!")

# --------------------------------------------------
# 5. FINAL SUMMARY
# --------------------------------------------------

print("\nMODEL TRAINING SUMMARY")

for name in trained_models:
    print("-", name)

print("\n COMPLETED!")
