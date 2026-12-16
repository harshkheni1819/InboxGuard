
import unittest
import sys
from pathlib import Path

# Add the src directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from risk_analyzer import calculate_risk

class TestRiskAnalyzer(unittest.TestCase):

    def test_low_risk_email(self):
        score, level = calculate_risk(
            [], [], [], 0, 0, 0.05, 0.10
        )
        self.assertEqual(score, 0)
        self.assertEqual(level, "LOW RISK")

    def test_medium_risk_from_probabilities(self):
        score, level = calculate_risk(
            [], [], [], 0, 0, 0.40, 0.30
        )
        self.assertEqual(score, 15)
        self.assertEqual(level, "LOW RISK")

    def test_model_disagreement(self):
        score, level = calculate_risk(
            [], [], [], 1, 0, 0.80, 0.40
        )
        self.assertEqual(score, 35)
        self.assertEqual(level, "MEDIUM RISK")

    def test_high_risk_from_probabilities(self):
        score, level = calculate_risk(
            [], [], [], 1, 1, 0.85, 0.80
        )
        self.assertEqual(score, 40)
        self.assertEqual(level, "MEDIUM RISK")

    def test_suspicious_indicators(self):
        score, level = calculate_risk(
            ["urgent", "password"],
            ["suspicious domain"],
            ["suspicious URL"],
            1, 1, 0.90, 0.85
        )
        self.assertEqual(score, 75)
        self.assertEqual(level, "HIGH RISK")

    def test_risk_score_cannot_exceed_100(self):
        score, level = calculate_risk(
            ["urgent"] * 20,
            ["suspicious domain"] * 10,
            ["suspicious URL"] * 10,
            1, 1, 0.95, 0.90
        )
        self.assertEqual(score, 100)
        self.assertEqual(level, "HIGH RISK")


if __name__ == "__main__":
    unittest.main()
