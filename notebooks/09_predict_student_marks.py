
import joblib
import pandas as pd

# Load the saved model
model = joblib.load("models/best_model.pkl")

print("STUDENT MARKS PREDICTION SYSTEM")
print("--------------------------------")

# Get input from user
study_hours = float(input("Enter study hours: "))

# Prepare input data
student_data = pd.DataFrame({
    "study_hours": [study_hours]
})

# Predict marks
prediction = model.predict(student_data)

print("--------------------------------")
print(f"Predicted Student Marks: {prediction[0]:.2f}")
