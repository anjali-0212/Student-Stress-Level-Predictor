from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "student_lifestyle_dataset.csv"
)


def load_dataset():
    """Load and validate the student lifestyle dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = [
        "Student_ID",
        "Study_Hours_Per_Day",
        "Extracurricular_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Social_Hours_Per_Day",
        "Physical_Activity_Hours_Per_Day",
        "GPA",
        "Stress_Level",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def prepare_data(df):
    """Prepare input features and target labels."""

    df = df.copy()

    # Remove rows with missing target labels.
    # Input missing values will be handled by the ML pipeline.
    df = df.dropna(subset=["Stress_Level"])

    # Remove duplicate records if any.
    df = df.drop_duplicates()

    # Remove rows with invalid target labels.
    valid_labels = ["Low", "Moderate", "High"]

    df["Stress_Level"] = (
        df["Stress_Level"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    df = df[df["Stress_Level"].isin(valid_labels)]

    # Input features
    feature_columns = [
        "Study_Hours_Per_Day",
        "Extracurricular_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Social_Hours_Per_Day",
        "Physical_Activity_Hours_Per_Day",
        "GPA",
    ]

    X = df[feature_columns]
    y = df["Stress_Level"]

    return X, y


def split_data(X, y):
    """Split data into training and testing sets."""

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )


if __name__ == "__main__":
    df = load_dataset()

    print("Original dataset shape:", df.shape)

    X, y = prepare_data(df)

    print("Input feature shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nTarget distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nData preparation completed successfully.")