
import re
from email.utils import parseaddr

FREE_EMAIL_PROVIDERS = [
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com",
    "icloud.com"
]

TRUSTED_BRANDS = [
    "google.com",
    "microsoft.com",
    "amazon.com",
    "paypal.com",
    "apple.com"
]


def analyze_sender(sender_email):

    findings = []

    # Extract sender email address
    name, email = parseaddr(sender_email)

    email = email.lower().strip()

    if "@" not in email:
        return ["Invalid sender email address"]

    domain = email.rsplit("@", 1)[-1]

    # Check 1: Normalize common character substitutions
    substitution_maps = [
        str.maketrans({
            "0": "o",
            "1": "l",
            "3": "e",
            "4": "a",
            "5": "s"
        }),
        str.maketrans({
            "0": "o",
            "1": "i",
            "3": "e",
            "4": "a",
            "5": "s"
        })
    ]

    normalized_domains = [
        domain.translate(mapping)
        for mapping in substitution_maps
    ]

    # Check 2: Brand impersonation
    for brand in TRUSTED_BRANDS:

        brand_name = brand.split(".")[0]

        if domain != brand and any(
            brand_name in normalized
            for normalized in normalized_domains
        ):
            findings.append(
                f"Possible brand impersonation: {brand_name}"
            )

    # Check 3: Suspicious sender domain words
    suspicious_words = [
        "secure",
        "verify",
        "account",
        "support",
        "bank",
        "login",
        "prize",
        "claim",
        "reward",
        "winner",
        "delivery",
        "payment",
        "alert",
        "password"
    ]

    # Split domain into individual words
    domain_words = re.split(r"[.-]", domain)

    for word in suspicious_words:

        if word in domain_words:
            findings.append(
                f"Sender domain contains suspicious word: {word}"
            )

    return findings
