"""Dataset-aware validation for the public academic demonstration.

Observed min/max values are descriptive limits of the supplied CSV, not
universal health or lifestyle recommendations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "student_lifestyle_dataset.csv"
FEATURES = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day",
    "GPA",
]
TIME_FEATURES = FEATURES[:5]
TARGET_CLASSES = ("Low", "Moderate", "High")
TIME_SUM_TOLERANCE = 0.05


def dataset_feature_ranges(dataset_path: Path | str = DATASET_PATH) -> dict[str, tuple[float, float]]:
    """Return observed min/max per model feature from the supplied CSV."""
    df = pd.read_csv(dataset_path)
    missing = [name for name in FEATURES if name not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing model features: {missing}")
    return {
        name: (float(df[name].min()), float(df[name].max()))
        for name in FEATURES
    }


def validate_inputs(
    values: Mapping[str, float],
    ranges: Mapping[str, tuple[float, float]] | None = None,
    time_tolerance: float = TIME_SUM_TOLERANCE,
) -> list[str]:
    """Return blocking validation messages for an out-of-domain form input."""
    ranges = ranges or dataset_feature_ranges()
    errors: list[str] = []

    missing = [name for name in FEATURES if name not in values]
    if missing:
        return [f"Missing required input(s): {', '.join(missing)}."]

    numeric: dict[str, float] = {}
    for name in FEATURES:
        try:
            value = float(values[name])
        except (TypeError, ValueError):
            errors.append(f"{name.replace('_', ' ')} must be a number.")
            continue
        if not pd.notna(value) or value in (float("inf"), float("-inf")):
            errors.append(f"{name.replace('_', ' ')} must be a finite number.")
            continue
        numeric[name] = value
        low, high = ranges[name]
        if value < low or value > high:
            errors.append(
                f"{name.replace('_', ' ')} is outside the supplied dataset range "
                f"({low:g} to {high:g}). This demo does not extrapolate beyond its dataset."
            )

    if all(name in numeric for name in TIME_FEATURES):
        total = sum(numeric[name] for name in TIME_FEATURES)
        if abs(total - 24.0) > time_tolerance:
            errors.append(
                f"The five daily time values total {total:.2f} hours; "
                "the supplied dataset records total 24 hours. Adjust the values to total 24."
            )

    return errors
