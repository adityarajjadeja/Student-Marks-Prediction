
# ==========================================
# STUDENT MARKS PREDICTION
# PHASE 2 - DATA UNDERSTANDING
# ==========================================

import pandas as pd
import os

# 1. Define dataset location
file_path = os.path.join("data", "student-mat.csv")

# 2. Check whether dataset exists
if not os.path.exists(file_path):
    raise FileNotFoundError(
        f"Dataset not found: {file_path}. "
        "Please place student-mat.csv inside the data folder."
    )

# 3. Load dataset
# Important: UCI CSV uses semicolon (;) as separator
df = pd.read_csv(file_path, sep=";")

print("\n========== DATASET LOADED SUCCESSFULLY ==========")

# 4. Display first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# 5. Display last five records
print("\nLAST FIVE RECORDS:")
print(df.tail())

# 6. Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# 7. Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 8. Data types
print("\nDATA TYPES:")
print(df.dtypes)

# 9. Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 10. Duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# 11. Statistical overview
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# 12. Target variable
print("\nTARGET VARIABLE: G3")
print(df["G3"].head())

print("\n========== BASIC INSPECTION COMPLETE ==========")
