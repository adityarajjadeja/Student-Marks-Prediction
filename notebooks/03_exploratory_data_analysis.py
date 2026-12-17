
# ==========================================
# STUDENT MARKS PREDICTION
# PHASE 3 - EXPLORATORY DATA ANALYSIS
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set visualization style
sns.set_theme(style="whitegrid")

# Create output folder if it does not exist
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

print("Dataset loaded successfully!")

# Display dataset information
print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())



# ==========================================
# MISSING VALUE ANALYSIS
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

missing = df.isnull().sum()

plt.figure(figsize=(12, 5))

missing.plot(kind="bar")

plt.title("Missing Values in Student Dataset")
plt.xlabel("Columns")
plt.ylabel("Number of Missing Values")
plt.xticks(rotation=90)

plt.tight_layout()
plt.savefig("outputs/missing_values.png")
plt.show()


# ==========================================
# DUPLICATE ANALYSIS
# ==========================================

duplicates = df.duplicated().sum()

print("\nTotal Duplicate Records:", duplicates)

print("\nTotal Rows:", len(df))


# ==========================================
# STUDY TIME DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="studytime")

plt.title("Distribution of Students by Weekly Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("outputs/study_time_distribution.png")
plt.show()

# Print student count in each category
print("\nStudy Time Distribution:")
print(df["studytime"].value_counts().sort_index())



# ==========================================
# EXAMINATION MARKS DISTRIBUTION
# ==========================================

plt.figure(figsize=(12, 5))

sns.histplot(
    data=df,
    x="G3",
    bins=20,
    kde=True
)

plt.title("Distribution of Final Examination Marks")
plt.xlabel("Final Marks (G3)")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("outputs/final_marks_distribution.png")
plt.show()


# ==========================================
# COMPARE ALL THREE EXAMINATION GRADES
# ==========================================

plt.figure(figsize=(10, 6))

for column in ["G1", "G2", "G3"]:
    sns.histplot(
        data=df,
        x=column,
        label=column,
        kde=True,
        alpha=0.35
    )

plt.title("Distribution of G1, G2 and G3 Marks")
plt.xlabel("Examination Marks")
plt.ylabel("Number of Students")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/examination_marks_comparison.png")
plt.show()


# Print marks statistics
print("\nExamination Marks Statistics:")
print(df[["G1", "G2", "G3"]].describe())



# ==========================================
# PREVIOUS GRADES VS FINAL GRADES
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="G1",
    y="G3",
    alpha=0.7
)

plt.title("First Period Marks vs Final Marks")
plt.xlabel("First Period Marks (G1)")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/g1_vs_g3.png")
plt.show()


plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="G2",
    y="G3",
    alpha=0.7
)

plt.title("Second Period Marks vs Final Marks")
plt.xlabel("Second Period Marks (G2)")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/g2_vs_g3.png")
plt.show()


# ==========================================
# ABSENCES VS FINAL MARKS
# ==========================================

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="absences",
    y="G3",
    alpha=0.7
)

plt.title("School Absences vs Final Examination Marks")
plt.xlabel("Number of Absences")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/absences_vs_marks.png")
plt.show()



# ==========================================
# CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include=["number"])

correlation = numeric_df.corr()

plt.figure(figsize=(15, 11))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Student Performance")

plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()


# Display correlation with final marks
print("\nCorrelation with Final Marks (G3):")

print(
    correlation["G3"]
    .sort_values(ascending=False)
)



# ==========================================
# BOX PLOT - FINAL MARKS
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, y="G3")

plt.title("Box Plot of Final Examination Marks")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/final_marks_boxplot.png")
plt.show()


# ==========================================
# BOX PLOT - PREVIOUS AND FINAL MARKS
# ==========================================

plt.figure(figsize=(9, 5))

marks_data = df[["G1", "G2", "G3"]]

sns.boxplot(data=marks_data)

plt.title("Comparison of Examination Marks")
plt.xlabel("Examination Period")
plt.ylabel("Marks")

plt.tight_layout()
plt.savefig("outputs/examination_marks_boxplot.png")
plt.show()


# ==========================================
# FINAL MARKS BY STUDY TIME
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="studytime",
    y="G3"
)

plt.title("Final Marks by Weekly Study Time Category")
plt.xlabel("Study Time Category")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/marks_by_studytime_boxplot.png")
plt.show()



# ==========================================
# STUDY TIME VS FINAL MARKS
# ==========================================

plt.figure(figsize=(9, 5))

sns.stripplot(
    data=df,
    x="studytime",
    y="G3",
    jitter=0.25,
    alpha=0.6
)

plt.title("Study Time Category vs Final Examination Marks")
plt.xlabel("Weekly Study Time Category")
plt.ylabel("Final Marks (G3)")

plt.tight_layout()
plt.savefig("outputs/studytime_vs_final_marks.png")
plt.show()


# Average final marks for each study time category
print("\nAverage Final Marks by Study Time:")

print(
    df.groupby("studytime")["G3"]
    .mean()
    .round(2)
)



# ==========================================
# FINAL EDA SUMMARY
# ==========================================

print("\n========== FINAL EDA SUMMARY ==========")

print("\nTotal Students:", len(df))

print("\nAverage Final Marks:")
print(round(df["G3"].mean(), 2))

print("\nMedian Final Marks:")
print(df["G3"].median())

print("\nHighest Final Marks:")
print(df["G3"].max())

print("\nLowest Final Marks:")
print(df["G3"].min())

print("\nAverage Study Time Category:")
print(round(df["studytime"].mean(), 2))

print("\nAverage Absences:")
print(round(df["absences"].mean(), 2))

print("\nTop Correlations with G3:")
print(
    correlation["G3"]
    .drop("G3")
    .sort_values(ascending=False)
    .head(5)
)

print("\n========== EDA COMPLETED ==========")
