import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hazard_model import RoadCondition, risk_score, severity


class TestRiskScore(unittest.TestCase):

    def test_perfect_road_is_low_risk(self):
        r = RoadCondition(surface_quality=10, visibility_m=300,
                          curve_severity=0, traffic_density=0)
        self.assertLess(risk_score(r), 10)

    def test_worst_case_is_critical(self):
        r = RoadCondition(surface_quality=0, visibility_m=10,
                          curve_severity=10, traffic_density=10)
        self.assertGreaterEqual(risk_score(r), 90)
        self.assertEqual(severity(risk_score(r)), "CRITICAL")

    def test_score_is_bounded(self):
        for q in range(11):
            for v in (0, 50, 150, 300):
                r = RoadCondition(q, v, 5, 5)
                self.assertTrue(0 <= risk_score(r) <= 100)

    def test_warning_sign_reduces_risk(self):
        without = RoadCondition(4, 80, 3, 5, has_warning_sign=False)
        with_sign = RoadCondition(4, 80, 3, 5, has_warning_sign=True)
        self.assertLess(risk_score(with_sign), risk_score(without))

    def test_severity_bands(self):
        self.assertEqual(severity(10), "LOW")
        self.assertEqual(severity(45), "MODERATE")
        self.assertEqual(severity(60), "HIGH")
        self.assertEqual(severity(90), "CRITICAL")


if __name__ == "__main__":
    unittest.main()
