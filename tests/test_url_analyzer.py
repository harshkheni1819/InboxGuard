
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from url_analyzer import analyze_url, extract_urls


class TestURLAnalyzer(unittest.TestCase):

    def test_detects_ip_address(self):
        findings = analyze_url("http://192.168.1.100/verify")
        self.assertTrue(
            any("IP address" in finding for finding in findings)
        )

    def test_detects_shortened_url(self):
        findings = analyze_url("https://bit.ly/abc123")
        self.assertTrue(
            any("shortened link" in finding for finding in findings)
        )

    def test_detects_suspicious_domain_words(self):
        findings = analyze_url("http://claim-prize.example.com/winner")
        self.assertTrue(
            any("suspicious word: claim" in finding for finding in findings)
        )

    def test_detects_hyphenated_domain(self):
        findings = analyze_url("http://delivery-payment.example.com/fee")
        self.assertTrue(
            any("hyphens" in finding for finding in findings)
        )

    def test_accepts_normal_url(self):
        findings = analyze_url("https://www.google.com")
        self.assertEqual(findings, [])

    def test_extracts_urls(self):
        email = "Visit https://example.com and http://google.com."
        urls = extract_urls(email)

        self.assertEqual(
            urls,
            ["https://example.com", "http://google.com"]
        )


if __name__ == "__main__":
    unittest.main()
