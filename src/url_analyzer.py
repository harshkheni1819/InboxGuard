
import re
import ipaddress
from urllib.parse import urlparse


def extract_urls(email_text):
    url_pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

    urls = re.findall(url_pattern, email_text)

    cleaned_urls = []

    for url in urls:
        url = url.rstrip(".,;:!?)]}")
        cleaned_urls.append(url)

    return cleaned_urls


def analyze_url(url):

    findings = []

    parsed_url = urlparse(
        url if url.startswith(("http://", "https://"))
        else "http://" + url
    )

    domain = (parsed_url.hostname or "").lower()

    if not domain:
        return ["Invalid or unrecognized URL hostname"]

    # Check 1: IP address
    try:
        ipaddress.ip_address(domain)
        findings.append(
            "URL uses an IP address instead of a domain name"
        )
    except ValueError:
        pass

    # Check 2: URL shortener
    shorteners = [
        "bit.ly", "tinyurl.com", "t.co",
        "shorturl.at", "is.gd"
    ]

    if domain in shorteners:
        findings.append("URL uses a shortened link")

    # Check 3: @ symbol
    if "@" in parsed_url.netloc:
        findings.append("URL contains an @ symbol")

    # Check 4: Suspicious subdomains
    suspicious_subdomains = [
        "login", "verify", "secure",
        "account", "bank", "update"
    ]

    domain_parts = domain.split(".")
    domain_words = re.split(r"[.-]", domain)

    subdomains = domain_parts[:-2] if len(domain_parts) > 2 else []

    for word in suspicious_subdomains:
        if word in subdomains:
            findings.append(
                f"URL contains suspicious subdomain: {word}"
            )

    # Check 5: Suspicious domain words
    suspicious_domain_words = [
        "login", "verify", "account",
        "secure", "bank", "support",
        "payment", "delivery", "claim",
        "prize", "reward", "password"
    ]

    for word in suspicious_domain_words:
        if word in domain_words[:-1]:
            findings.append(
                f"URL domain contains suspicious word: {word}"
            )

    # Check 6: Hyphens in domain
    if "-" in domain:
        findings.append(
            "URL domain contains hyphens"
        )

    # Check 7: Unusual ports
    try:
        port = parsed_url.port

        if port and port not in [80, 443]:
            findings.append(
                f"URL uses an unusual port: {port}"
            )

    except ValueError:
        findings.append("URL contains an invalid port")

    # Check 8: Suspicious URL keywords
    suspicious_words = [
        "login", "verify", "account",
        "password", "secure", "update", "bank"
    ]

    for word in suspicious_words:
        if word in url.lower():
            findings.append(
                f"URL contains suspicious keyword: {word}"
            )

    return findings
