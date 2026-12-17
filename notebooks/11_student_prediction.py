
import pandas as pd
import joblib

# --------------------------------------------------
# 1. LOAD SAVED PREPROCESSOR AND MODEL
# --------------------------------------------------

preprocessor = joblib.load("models/preprocessor.pkl")

model = joblib.load("models/best_model.pkl")

print("\n====================================")
print("      STUDENT MARKS PREDICTOR")
print("====================================")

# --------------------------------------------------
# 2. TAKE STUDENT INFORMATION
# --------------------------------------------------

student = {}

numerical_columns = [
    "age", "Medu", "Fedu", "traveltime",
    "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc",
    "health", "absences", "G1", "G2"
]

categorical_columns = [
    "school", "sex", "address", "famsize",
    "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup",
    "paid", "activities", "nursery",
    "higher", "internet", "romantic"
]

print("\nENTER NUMERICAL DETAILS")

for column in numerical_columns:
    value = float(input(f"Enter {column}: "))
    student[column] = value

print("\nENTER CATEGORICAL DETAILS")

for column in categorical_columns:
    value = input(f"Enter {column}: ").strip()
    student[column] = value

# --------------------------------------------------
# 3. CONVERT INPUT INTO DATAFRAME
# --------------------------------------------------

student_df = pd.DataFrame([student])

# --------------------------------------------------
# 4. APPLY SAME PREPROCESSING
# --------------------------------------------------

student_processed = preprocessor.transform(student_df)

# --------------------------------------------------
# 5. PREDICT STUDENT MARKS
# --------------------------------------------------

prediction = model.predict(student_processed)

predicted_marks = prediction[0]

predicted_marks = max(0, min(20, predicted_marks))

# --------------------------------------------------
# 6. DISPLAY RESULT
# --------------------------------------------------

print("\n====================================")
print("       PREDICTION RESULT")
print("====================================")

print(f"Predicted Final Marks: {predicted_marks:.2f}/20")

print("====================================")
