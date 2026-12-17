# Student Marks Prediction Using Machine Learning

## Project Overview
This project predicts students' final academic marks (G3) using Machine Learning techniques based on demographic, social, family, and academic information.

The objective is to analyze student performance and build a predictive model that estimates final marks based on previously available student information.

## Problem Statement
Educational institutions can use student performance data to understand academic patterns and identify factors associated with student outcomes.

This project uses regression algorithms to predict students' final grades.

## Dataset
- Dataset: Student Performance (Math)
- Target Variable: G3 (Final Grade)
- Input Features: Student demographics, family background, study habits, previous grades, and other factors.
- Data Format: CSV

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code
- Git and GitHub

## Machine Learning Algorithms
Four regression algorithms were implemented and compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Model Performance

The best-performing model was Gradient Boosting Regressor.

| Metric | Result |
|---|---:|
| MAE | 1.1504 |
| MSE | 3.9278 |
| RMSE | 1.9819 |
| R² Score | 0.8084 |

The model achieved an R² score of approximately 80.84% on the evaluation dataset.

## Project Workflow
1. Data Understanding
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Machine Learning Model Training
6. Model Evaluation
7. Model Comparison
8. Best Model Selection and Saving
9. Student Marks Prediction

## Project Structure

```text
Student-Marks-Prediction/
│
├── data/
│   └── student-mat.csv
│
├── notebooks/
│   └── Python project scripts
│
├── models/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   └── all_trained_models.pkl
│
├── outputs/
│   └── Evaluation results and processed datasets
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project Folder

```bash
cd Student-Marks-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Student Marks Prediction

```bash
python notebooks/11_student_prediction.py
```

Enter the requested student information to generate a predicted final grade.

## Key Learnings
- Data preprocessing and feature engineering
- Exploratory Data Analysis
- Handling numerical and categorical variables
- Training multiple regression models
- Model evaluation using MAE, MSE, RMSE and R²
- Model serialization using Joblib
- Building a reusable prediction system

## Future Improvements
- Develop an interactive web application using Streamlit.
- Add more prediction visualizations.
- Improve model performance through hyperparameter tuning.
- Deploy the prediction application online.

## Author
**Aditya Jadeja**

Data Science | Machine Learning | Python

