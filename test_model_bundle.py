import unittest
from pathlib import Path
import sys
import joblib
import sklearn
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ModelBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "models" / "stress_model.joblib")
        cls.data = pd.read_csv(ROOT / "dataset" / "student_lifestyle_dataset.csv")

    def test_saved_model_version_matches_environment(self):
        self.assertEqual(self.bundle["sklearn_version"], sklearn.__version__)

    def test_bundle_has_six_expected_features(self):
        self.assertEqual(len(self.bundle["feature_names"]), 6)
        self.assertNotIn("Student_ID", self.bundle["feature_names"])

    def test_model_predicts_only_documented_dataset_classes(self):
        features = self.bundle["feature_names"]
        predictions = set(self.bundle["model"].predict(self.data[features]))
        self.assertEqual(predictions, {"Low", "Moderate", "High"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
