
# Suspicious keyword categories

SUSPICIOUS_KEYWORDS = {
    "Urgency": [
        "urgent",
        "immediately",
        "act now",
        "limited time",
        "expire",
        "suspended"
    ],

    "Financial Threats": [
        "bank account",
        "account suspended",
        "account blocked",
        "permanent closure"
    ],

    "Credential Requests": [
        "password",
        "verify your account",
        "confirm your identity",
        "login details"
    ],

    "Prize and Rewards": [
        "won",
        "winner",
        "free prize",
        "claim your reward",
        "congratulations"
    ],

    "Suspicious Actions": [
        "click here",
        "open the link",
        "download now",
        "verify immediately"
    ]
}


def analyze_email(email_text):

    findings = []

    email_text = email_text.lower()

    for category, keywords in SUSPICIOUS_KEYWORDS.items():

        for keyword in keywords:

            if keyword in email_text:

                findings.append({
                    "category": category,
                    "keyword": keyword
                })

    return findings
