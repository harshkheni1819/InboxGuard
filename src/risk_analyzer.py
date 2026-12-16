
def calculate_risk(
    findings,
    sender_findings,
    url_findings,
    nb_prediction,
    lr_prediction,
    nb_spam_probability,
    lr_spam_probability
):
    risk_score = 0

    # 1. Model probability assessment
    average_spam_probability = (
        nb_spam_probability + lr_spam_probability
    ) / 2

    if average_spam_probability >= 0.70:
        risk_score += 40
    elif average_spam_probability >= 0.50:
        risk_score += 25
    elif average_spam_probability >= 0.35:
        risk_score += 15
    elif average_spam_probability >= 0.20:
        risk_score += 5

    # 2. Model disagreement assessment
    probability_difference = abs(
        nb_spam_probability - lr_spam_probability
    )

    if probability_difference >= 0.20:
        risk_score += 10

    # 3. Suspicious content indicators
    risk_score += len(findings) * 5

    # 4. Suspicious sender indicators
    risk_score += len(sender_findings) * 10

    # 5. Suspicious URL indicators
    risk_score += len(url_findings) * 15

    # 6. Keep score within 0–100
    risk_score = min(risk_score, 100)

    # 7. Determine risk level
    if risk_score >= 60:
        risk_level = "HIGH RISK"
    elif risk_score >= 30:
        risk_level = "MEDIUM RISK"
    else:
        risk_level = "LOW RISK"

    return risk_score, risk_level
