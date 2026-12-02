"""Reproducible training and evaluation for the academic demo.

Model selection uses five-fold CV on the training partition only. Holdout
metrics are computed for comparison after selection and are never used to
choose the estimator. The selected production model is then refit on all rows.
"""
from __future__ import annotations

from pathlib import Path
import json
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_preprocessing import load_dataset, prepare_data, split_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "stress_model.joblib"


def create_models():
    """Return the three candidate classifier pipelines used in the project."""
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier

    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
    }


def _write_audit(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    time_cols = [
        "Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day",
        "Sleep_Hours_Per_Day", "Social_Hours_Per_Day",
        "Physical_Activity_Hours_Per_Day",
    ]
    totals = df[time_cols].sum(axis=1)
    audit = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows_excluding_id_and_target": int(
            df.drop(columns=["Student_ID", "Stress_Level"]).duplicated().sum()
        ),
        "student_id_used_as_feature": False,
        "model_features": list(X.columns),
        "target_column": "Stress_Level",
        "target_class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "observed_feature_ranges": {
            col: {"min": float(X[col].min()), "max": float(X[col].max())}
            for col in X.columns
        },
        "daily_time_sum_min": float(totals.min()),
        "daily_time_sum_max": float(totals.max()),
        "daily_time_sum_is_24_for_all_rows": bool(np.allclose(totals, 24.0, atol=0.05)),
        "target_generation_documented_in_dataset": False,
        "target_label_methodology": "Not documented in the supplied CSV; do not infer a generation rule.",
        "interpretation": (
            "Tree models can achieve very high scores on this dataset. This may indicate highly "
            "separable or rule-derived labels. No independent external labelled validation data "
            "was supplied, so results must not be presented as real-world or clinical validity."
        ),
    }
    (RESULTS_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def train_and_compare_models():
    df = load_dataset()
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    rows = []
    holdout_models = {}
    for name, estimator in create_models().items():
        cv_scores = cross_validate(
            clone(estimator), X_train, y_train, cv=cv,
            scoring=scoring, n_jobs=-1, return_train_score=False,
        )
        fitted = clone(estimator).fit(X_train, y_train)
        pred = fitted.predict(X_test)
        holdout_models[name] = (fitted, pred)
        rows.append({
            "Model": name,
            "CV_Accuracy_Mean": float(cv_scores["test_accuracy"].mean()),
            "CV_Accuracy_Std": float(cv_scores["test_accuracy"].std()),
            "CV_Precision_Macro_Mean": float(cv_scores["test_precision_macro"].mean()),
            "CV_Recall_Macro_Mean": float(cv_scores["test_recall_macro"].mean()),
            "CV_F1_Macro_Mean": float(cv_scores["test_f1_macro"].mean()),
            "CV_F1_Macro_Std": float(cv_scores["test_f1_macro"].std()),
            "Holdout_Accuracy": float(accuracy_score(y_test, pred)),
            "Holdout_Precision_Macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "Holdout_Recall_Macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "Holdout_F1_Macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        })

    comparison = pd.DataFrame(rows).sort_values(
        ["CV_F1_Macro_Mean", "CV_Accuracy_Mean"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Model selection is based only on CV macro-F1 from the training partition.
    best_name = str(comparison.iloc[0]["Model"])
    selected_holdout_model, selected_holdout_pred = holdout_models[best_name]

    # Evaluate the selected model on the untouched holdout partition.
    metrics = {
        "Model": best_name,
        "Accuracy": float(accuracy_score(y_test, selected_holdout_pred)),
        "Precision_Macro": float(precision_score(y_test, selected_holdout_pred, average="macro", zero_division=0)),
        "Recall_Macro": float(recall_score(y_test, selected_holdout_pred, average="macro", zero_division=0)),
        "F1_Macro": float(f1_score(y_test, selected_holdout_pred, average="macro", zero_division=0)),
        "Evaluation_Set": "Fixed stratified 20% holdout; model selected using training CV only",
    }
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / "evaluation_metrics.csv", index=False)

    report = classification_report(
        y_test, selected_holdout_pred, labels=["Low", "Moderate", "High"],
        output_dict=True, zero_division=0,
    )
    (RESULTS_DIR / "saved_model_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    ConfusionMatrixDisplay.from_predictions(
        y_test, selected_holdout_pred, labels=["Low", "Moderate", "High"],
        display_labels=["Low", "Moderate", "High"], cmap="Blues", values_format="d",
    )
    plt.title(f"Holdout Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=220)
    plt.close()

    # Refit selected estimator on all supplied rows for the interactive demo.
    production_model = clone(create_models()[best_name]).fit(X, y)
    bundle = {
        "model": production_model,
        "model_name": best_name,
        "feature_names": list(X.columns),
        "class_names": list(production_model.classes_),
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "python_version": platform.python_version(),
        "training_rows": int(len(X)),
        "model_selection_metric": "mean 5-fold training CV macro-F1",
        "holdout_metrics_file": "results/evaluation_metrics.csv",
        "warning": "Dataset labels are undocumented; this is not a validated real-world stress assessment.",
    }
    joblib.dump(bundle, MODEL_PATH)

    classifier = production_model.named_steps.get("classifier")
    if hasattr(classifier, "feature_importances_"):
        importance = pd.DataFrame({
            "Feature": list(X.columns),
            "Importance": classifier.feature_importances_,
        }).sort_values("Importance", ascending=False)
        importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    else:
        (RESULTS_DIR / "feature_importance.csv").write_text("Feature,Importance\n", encoding="utf-8")

    audit = _write_audit(df, X, y)
    print(f"Selected model (training CV macro-F1): {best_name}")
    print("Holdout metrics:", json.dumps(metrics, indent=2))
    print("Saved model:", MODEL_PATH)
    print("Audit:", json.dumps(audit, indent=2))
    return comparison, metrics, audit


if __name__ == "__main__":
    comparison, metrics, audit = train_and_compare_models()
    print("\nModel comparison:\n", comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
