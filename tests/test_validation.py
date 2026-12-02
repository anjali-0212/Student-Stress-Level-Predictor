import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation import dataset_feature_ranges, validate_inputs


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranges = dataset_feature_ranges()
        cls.valid = {
            "Study_Hours_Per_Day": 7.0,
            "Extracurricular_Hours_Per_Day": 2.0,
            "Sleep_Hours_Per_Day": 7.5,
            "Social_Hours_Per_Day": 3.0,
            "Physical_Activity_Hours_Per_Day": 4.5,
            "GPA": 3.0,
        }

    def test_valid_dataset_range_and_24_hour_total(self):
        self.assertEqual(validate_inputs(self.valid, self.ranges), [])

    def test_out_of_dataset_range_is_blocked(self):
        values = dict(self.valid)
        values["Study_Hours_Per_Day"] = 11.0
        self.assertTrue(any("outside the supplied dataset range" in e for e in validate_inputs(values, self.ranges)))

    def test_daily_total_must_be_24(self):
        values = dict(self.valid)
        values["Social_Hours_Per_Day"] = 2.0
        self.assertTrue(any("total" in e and "24" in e for e in validate_inputs(values, self.ranges)))

    def test_missing_feature_is_reported(self):
        values = dict(self.valid)
        values.pop("GPA")
        self.assertTrue(any("Missing required" in e for e in validate_inputs(values, self.ranges)))

    def test_gpa_out_of_range_is_blocked(self):
        values = dict(self.valid)
        values["GPA"] = 4.2
        self.assertTrue(any("GPA" in e for e in validate_inputs(values, self.ranges)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
