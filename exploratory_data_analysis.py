from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "student_lifestyle_dataset.csv"
)

# Load the dataset
df = pd.read_csv(DATASET_PATH)

# Display basic information
print("Dataset shape:", df.shape)

print("\nStress level distribution:")
print(df["Stress_Level"].value_counts())

# Graph 1: Stress category distribution
stress_counts = df["Stress_Level"].value_counts()

stress_counts.plot(
    kind="bar",
    xlabel="Stress Level",
    ylabel="Number of Students",
    title="Distribution of Student Stress Levels"
)

plt.tight_layout()
plt.show()

# Graph 2: Average study hours by stress level
df.groupby("Stress_Level")[
    "Study_Hours_Per_Day"
].mean().plot(
    kind="bar",
    xlabel="Stress Level",
    ylabel="Average Study Hours",
    title="Average Study Hours by Stress Level"
)

plt.tight_layout()
plt.show()

# Graph 3: Average sleep hours by stress level
df.groupby("Stress_Level")[
    "Sleep_Hours_Per_Day"
].mean().plot(
    kind="bar",
    xlabel="Stress Level",
    ylabel="Average Sleep Hours",
    title="Average Sleep Hours by Stress Level"
)

plt.tight_layout()
plt.show()

# Graph 4: Average physical activity by stress level
df.groupby("Stress_Level")[
    "Physical_Activity_Hours_Per_Day"
].mean().plot(
    kind="bar",
    xlabel="Stress Level",
    ylabel="Average Physical Activity Hours",
    title="Average Physical Activity by Stress Level"
)

plt.tight_layout()
plt.show()

# Graph 5: Average GPA by stress level
df.groupby("Stress_Level")["GPA"].mean().plot(
    kind="bar",
    xlabel="Stress Level",
    ylabel="Average GPA",
    title="Average GPA by Stress Level"
)

plt.tight_layout()
plt.show()