
import joblib
import json
from pathlib import Path

from email_analyzer import analyze_email
from url_analyzer import extract_urls, analyze_url
from preprocess_text import preprocess_text
from sender_analyzer import analyze_sender
from risk_analyzer import calculate_risk


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "src" / "models"


# ==========================================
# MODEL THRESHOLDS
# ==========================================

# ==========================================
# LOAD SELECTED MODEL THRESHOLDS
# ==========================================

THRESHOLD_PATH = MODEL_DIR / "thresholds.json"

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    thresholds = json.load(file)

NB_THRESHOLD = float(thresholds["naive_bayes"])

LR_THRESHOLD = float(thresholds["logistic_regression"])


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

print("Loading InboxGuard models...")

nb_model = joblib.load(
    MODEL_DIR / "naive_bayes_model.pkl"
)

lr_model = joblib.load(
    MODEL_DIR / "logistic_regression_model.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

print("Models loaded successfully!")


# ==========================================
# GET SPAM PROBABILITY
# ==========================================

def get_spam_probability(model, email_features):

    spam_class_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        email_features
    )[0]

    return probabilities[spam_class_index]


# ==========================================
# PREDICT EMAIL
# ==========================================

def predict_email(email_text, sender_email):

    # ======================================
    # 1. TEXT PREPROCESSING
    # ======================================

    processed_email = preprocess_text(email_text)

    email_features = vectorizer.transform(
        [processed_email]
    )

    # ======================================
    # 2. MODEL PREDICTIONS
    # ======================================

    nb_spam_probability = get_spam_probability(
        nb_model,
        email_features
    )

    lr_spam_probability = get_spam_probability(
        lr_model,
        email_features
    )

    # Apply selected validation thresholds
    nb_prediction = int(
        nb_spam_probability >= NB_THRESHOLD
    )

    lr_prediction = int(
        lr_spam_probability >= LR_THRESHOLD
    )

    # Confidence of the predicted class
    nb_confidence = (
        nb_spam_probability
        if nb_prediction == 1
        else 1 - nb_spam_probability
    ) * 100

    lr_confidence = (
        lr_spam_probability
        if lr_prediction == 1
        else 1 - lr_spam_probability
    ) * 100

    # ======================================
    # 3. EMAIL KEYWORD ANALYSIS
    # ======================================

    findings = analyze_email(email_text)

    # ======================================
    # 4. SENDER SECURITY ANALYSIS
    # ======================================

    sender_findings = analyze_sender(
        sender_email
    )

    # ======================================
    # 5. URL SECURITY ANALYSIS
    # ======================================

    urls = extract_urls(email_text)

    url_findings = []

    for url in urls:

        findings_for_url = analyze_url(url)

        url_findings.extend(
            findings_for_url
        )

    # ======================================
    # 6. OVERALL RISK ASSESSMENT
    # ======================================

    risk_score, risk_level = calculate_risk(
        findings,
        sender_findings,
        url_findings,
        nb_prediction,
        lr_prediction,
        nb_spam_probability,
        lr_spam_probability
    )

    # ======================================
    # 7. DISPLAY MODEL PREDICTIONS
    # ======================================

    print("\n========== INBOXGUARD EMAIL ANALYSIS ==========")

    print("\nMODEL THRESHOLDS")

    print(f"Naive Bayes Threshold: {NB_THRESHOLD:.2f}")

    print(f"Logistic Regression Threshold: {LR_THRESHOLD:.2f}")

    print("\nNaive Bayes Prediction:")

    print(
        "SPAM" if nb_prediction == 1
        else "LEGITIMATE"
    )

    print(f"Spam Probability: {nb_spam_probability * 100:.2f}%")

    print(f"Prediction Confidence: {nb_confidence:.2f}%")

    print("\nLogistic Regression Prediction:")

    print(
        "SPAM" if lr_prediction == 1
        else "LEGITIMATE"
    )

    print(f"Spam Probability: {lr_spam_probability * 100:.2f}%")

    print(f"Prediction Confidence: {lr_confidence:.2f}%")

    # ======================================
    # 8. EXPLAINABLE EMAIL ANALYSIS
    # ======================================

    print("\n========== EXPLAINABLE EMAIL ANALYSIS ==========")

    if findings:

        print("\nSuspicious indicators found:\n")

        for finding in findings:

            print(
                f"Category: {finding['category']} | "
                f"Keyword: {finding['keyword']}"
            )

    else:

        print("\nNo suspicious keywords detected.")

    # ======================================
    # 9. SENDER SECURITY ANALYSIS
    # ======================================

    print("\n========== SENDER SECURITY ANALYSIS ==========")

    if sender_findings:

        for finding in sender_findings:

            print(f"- {finding}")

    else:

        print("No suspicious sender patterns detected.")

    # ======================================
    # 10. URL SECURITY ANALYSIS
    # ======================================

    print("\n========== URL SECURITY ANALYSIS ==========")

    if urls:

        for url in urls:

            print(f"\nDetected URL: {url}")

            findings_for_url = analyze_url(url)

            if findings_for_url:

                print("Warnings:")

                for warning in findings_for_url:

                    print(f"- {warning}")

            else:

                print("No suspicious URL patterns detected.")

    else:

        print("No URLs found in this email.")

    # ======================================
    # 11. OVERALL RISK ASSESSMENT
    # ======================================

    print("\n========== OVERALL RISK ASSESSMENT ==========")

    print("Risk Score:", risk_score)

    print("Risk Level:", risk_level)


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\nWelcome to InboxGuard!")

    print("\nPaste your complete email below.")

    print("When finished, press Ctrl+Z and then Enter.")

    email_lines = []

    while True:

        try:

            line = input()

            email_lines.append(line)

        except EOFError:

            break

    email_text = "\n".join(email_lines)

    if email_text.strip():

        sender_email = input(
            "\nEnter sender email address: "
        )

        predict_email(
            email_text,
            sender_email
        )

    else:

        print("No email entered. Please try again.")
