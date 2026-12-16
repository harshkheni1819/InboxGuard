
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from sender_analyzer import analyze_sender


class TestSenderAnalyzer(unittest.TestCase):

    def test_detects_prize_domain(self):
        findings = analyze_sender("winner@prize-claim-rewards.com")
        self.assertTrue(
            any("prize" in finding.lower() for finding in findings)
        )

    def test_detects_payment_domain(self):
        findings = analyze_sender("support@delivery-payment-alert.example")
        self.assertTrue(
            any("payment" in finding.lower() for finding in findings)
        )

    def test_detects_bank_verification_domain(self):
        findings = analyze_sender("security@bank-account-verify.com")
        self.assertTrue(
            any("bank" in finding.lower() for finding in findings)
        )

    def test_detects_brand_impersonation(self):
        findings = analyze_sender("support@paypa1.com")
        self.assertTrue(
            any("impersonation" in finding.lower() for finding in findings)
        )

    def test_accepts_gmail_sender(self):
        findings = analyze_sender("customer@gmail.com")
        self.assertEqual(findings, [])

    def test_accepts_normal_company_sender(self):
        findings = analyze_sender("hr@company.com")
        self.assertEqual(findings, [])

    def test_accepts_trusted_brand_domain(self):
        findings = analyze_sender("admin@amazon.com")
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
