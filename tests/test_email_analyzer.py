
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from email_analyzer import analyze_email


class TestEmailAnalyzer(unittest.TestCase):

    def test_detects_urgency_keywords(self):
        findings = analyze_email(
            "Your account is urgent. Act immediately before it expires."
        )
        categories = [item["category"] for item in findings]

        self.assertIn("Urgency", categories)

    def test_detects_credential_requests(self):
        findings = analyze_email(
            "Please verify your account and confirm your identity."
        )
        categories = [item["category"] for item in findings]

        self.assertIn("Credential Requests", categories)

    def test_detects_prize_keywords(self):
        findings = analyze_email(
            "Congratulations! You won a free prize. Claim your reward."
        )
        categories = [item["category"] for item in findings]

        self.assertIn("Prize and Rewards", categories)

    def test_detects_suspicious_actions(self):
        findings = analyze_email(
            "Click here to download now."
        )
        categories = [item["category"] for item in findings]

        self.assertIn("Suspicious Actions", categories)

    def test_detects_financial_threats(self):
        findings = analyze_email(
            "Your bank account has been suspended."
        )
        categories = [item["category"] for item in findings]

        self.assertIn("Financial Threats", categories)

    def test_clean_email_has_no_findings(self):
        findings = analyze_email(
            "Hello, the team meeting is scheduled for Monday. Thank you."
        )

        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
