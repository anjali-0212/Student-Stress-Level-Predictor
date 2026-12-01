"""Display the latest evaluation artefacts created by src.train_model."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def evaluate_selected_model():
    metrics_path = RESULTS / "evaluation_metrics.csv"
    comparison_path = RESULTS / "model_comparison.csv"
    if not metrics_path.exists() or not comparison_path.exists():
        raise FileNotFoundError(
            "Evaluation artefacts are missing. Run `python -m src.train_model` first."
        )
    metrics = pd.read_csv(metrics_path)
    comparison = pd.read_csv(comparison_path)
    print("Selected model holdout metrics:")
    print(metrics.to_string(index=False))
    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print("\nConfusion matrix:", RESULTS / "confusion_matrix.png")
    return metrics, comparison


if __name__ == "__main__":
    evaluate_selected_model()
