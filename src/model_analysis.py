"""Run the complete leakage-aware training and analysis workflow."""
from src.train_model import train_and_compare_models


def run_model_analysis():
    return train_and_compare_models()


if __name__ == "__main__":
    run_model_analysis()
