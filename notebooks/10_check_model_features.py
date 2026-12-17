
import joblib

# Load saved model
model = joblib.load("models/best_model.pkl")

print("MODEL NAME:", type(model).__name__)

print("\nTOTAL FEATURES REQUIRED:")
print(model.n_features_in_)

print("\nFEATURE NAMES REQUIRED:")
for feature in model.feature_names_in_:
    print(feature)
