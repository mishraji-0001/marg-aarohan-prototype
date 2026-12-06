"""
Tests for the trained hazard classifier.

Run from the repo root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model")))

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "marg_classifier.joblib")
HAS_MODEL = os.path.exists(MODEL_PATH)

if HAS_MODEL:
    import joblib
    import pandas as pd
    BUNDLE = joblib.load(MODEL_PATH)


@unittest.skipUnless(HAS_MODEL, "model not trained yet - run python model/train.py")
class TestClassifier(unittest.TestCase):

    def predict(self, values):
        row = pd.DataFrame([values], columns=BUNDLE["features"])
        return BUNDLE["model"].predict(row)[0]

    def test_perfect_road_is_low(self):
        # surface 10, visibility 300, curve 0, traffic 0, sign 0, 100, rain 0, day
        self.assertEqual(self.predict([10, 300, 0, 0, 0, 100, 0, 0]), "LOW")

    def test_worst_case_is_critical(self):
        # broken surface, 10m visibility, hairpin, dense traffic, no sign, rain, night
        self.assertEqual(self.predict([0, 10, 10, 10, 0, 100, 50, 1]), "CRITICAL")

    def test_warning_sign_never_increases_risk(self):
        order = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}
        without = order[self.predict([4, 80, 3, 5, 0, 80, 20, 1])]
        with_sign = order[self.predict([4, 80, 3, 5, 1, 80, 20, 1])]
        self.assertLessEqual(with_sign, without)

    def test_predictions_are_valid_classes(self):
        valid = set(BUNDLE["classes"])
        for surface in (0, 5, 10):
            for curve in (0, 5, 10):
                self.assertIn(self.predict([surface, 100, curve, 5, 0, 60, 0, 0]), valid)

    def test_confidence_sums_to_one(self):
        row = pd.DataFrame([[5, 120, 4, 6, 0, 70, 15, 1]], columns=BUNDLE["features"])
        proba = BUNDLE["model"].predict_proba(row)[0]
        self.assertAlmostEqual(float(sum(proba)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
