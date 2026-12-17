
import pandas as pd

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Independent variables (all columns except G3)
X = df.drop(columns=["G3"])

# Dependent variable (final examination grade)
y = df["G3"]

# Display information
print("INDEPENDENT VARIABLES (X)")
print(X.head())

print("\nDEPENDENT VARIABLE (y)")
print(y.head())

print("\nX SHAPE:", X.shape)
print("y SHAPE:", y.shape)

print("\nINPUT FEATURES:")
print(X.columns.tolist())

print("\nTARGET VARIABLE:")
print(y.name)
