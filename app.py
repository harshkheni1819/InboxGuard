import streamlit as st
import sys
import html
import pandas as pd

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="InboxGuard | Email Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ==========================================================
# 2. IMPORT PROJECT MODULES
# ==========================================================

from predict_email import (
    nb_model,
    lr_model,
    vectorizer,
    NB_THRESHOLD,
    LR_THRESHOLD,
    get_spam_probability
)

from preprocess_text import preprocess_text
from email_analyzer import analyze_email
from sender_analyzer import analyze_sender
from url_analyzer import extract_urls, analyze_url
from risk_analyzer import calculate_risk


# ==========================================================
# 3. CUSTOM LIGHT THEME + READABLE TEXT COLORS
# ==========================================================

st.markdown("""
<style>

/* Main theme */
:root {
    color-scheme: light;
}

.stApp {
    background: #f5f7fb;
    color: #1e293b;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* General text contrast */
.stApp,
.stApp p,
.stApp li,
.stApp label,
.stApp small {
    color: #334155;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #14213d !important;
}

/* Streamlit markdown content */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #334155;
}

[data-testid="stCaptionContainer"],
.stCaption {
    color: #64748b !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #334155 !important;
}

.sidebar-brand {
    padding: 12px 4px 22px;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 24px;
}

.sidebar-logo {
    font-size: 24px;
    font-weight: 850;
    color: #14213d !important;
    letter-spacing: -0.8px;
}

.sidebar-subtitle {
    color: #64748b !important;
    font-size: 11px;
    margin-top: 5px;
}

.nav-heading {
    color: #64748b !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin: 22px 0 12px 5px;
}

.nav-item {
    padding: 12px;
    margin: 5px 0;
    border-radius: 9px;
    color: #475569 !important;
    font-size: 14px;
}

.nav-active {
    background: #eff6ff;
    color: #1d4ed8 !important;
    font-weight: 750;
    border-left: 3px solid #2563eb;
}

.model-status {
    background: #f0fdf4;
    border: 1px solid #dcfce7;
    border-radius: 9px;
    padding: 11px;
    margin: 8px 0;
    color: #166534 !important;
    font-size: 12px;
    font-weight: 650;
}

/* Main header */
.header-title {
    font-size: 34px;
    font-weight: 850;
    color: #14213d !important;
    letter-spacing: -1.2px;
}

.header-description {
    font-size: 14px;
    color: #475569 !important;
    margin-top: 5px;
}

.system-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 13px;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 30px;
    color: #166534 !important;
    font-size: 11px;
    font-weight: 800;
}

.status-dot {
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: #22c55e;
}

/* Section headings */
.section-title {
    font-size: 22px;
    font-weight: 800;
    color: #14213d !important;
    margin-top: 12px;
}

.section-description {
    color: #475569 !important;
    font-size: 13px;
    margin-top: 4px;
}

/* Scanner form */
div[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 14px rgba(15,23,42,0.04);
}

.stTextInput input,
.stTextArea textarea {
    background: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 9px !important;
    caret-color: #1e293b !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

.stTextInput label,
.stTextArea label {
    color: #1e293b !important;
    font-weight: 650 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}

/* Result cards */
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 15px;
    padding: 22px;
    min-height: 175px;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
}

.result-card-blue {
    border-top: 4px solid #2563eb;
}

.result-card-purple {
    border-top: 4px solid #7c3aed;
}

.result-label {
    color: #475569 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.8px;
    margin-bottom: 12px;
}

.result-value {
    color: #14213d;
    font-size: 29px;
    font-weight: 850;
    margin-bottom: 8px;
}

.result-detail {
    color: #475569 !important;
    font-size: 12px;
    margin-top: 5px;
}

.risk-badge {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 800;
}

.risk-bar {
    height: 9px;
    background: #e2e8f0;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 16px;
}

.risk-fill {
    height: 100%;
    border-radius: 20px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 14px;
    border-bottom: 1px solid #e2e8f0;
}

.stTabs [data-baseweb="tab"] {
    color: #475569 !important;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    color: #1d4ed8 !important;
}

/* Streamlit metrics */
[data-testid="stMetricValue"] {
    color: #14213d !important;
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricDelta"] {
    color: #475569 !important;
}

/* Analysis findings */
.finding-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #e11d48;
    padding: 13px 15px;
    margin: 9px 0;
    border-radius: 9px;
    color: #334155 !important;
    font-size: 13px;
}

.safe-card {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 14px;
    color: #166534 !important;
    font-size: 13px;
}

/* Alerts */
[data-testid="stAlert"] p {
    color: #334155 !important;
}

/* Expanders */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #1e293b !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: #ffffff;
    color: #1e293b !important;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #e2e8f0;
}

/* Footer */
.footer {
    color: #64748b !important;
    text-align: center;
    font-size: 12px;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 4. SESSION STATE
# ==========================================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


# ==========================================================
# 5. ANALYSIS FUNCTION
# ==========================================================

def perform_analysis(sender_email, email_subject, email_body):

    # Match the training pipeline: preprocess subject and body separately,
    # then combine the cleaned text before TF-IDF transformation.
    processed_subject = preprocess_text(email_subject)
    processed_body = preprocess_text(email_body)
    processed_email = (processed_subject + " " + processed_body).strip()
    email_features = vectorizer.transform([processed_email])

    # Keep the original text together for the explainable security checks.
    email_text = f"Subject: {email_subject}\n\n{email_body}".strip()

    # Model spam probabilities (0.0 to 1.0)
    nb_spam_probability = get_spam_probability(
        nb_model,
        email_features
    )

    lr_spam_probability = get_spam_probability(
        lr_model,
        email_features
    )

    # Apply saved classification thresholds
    nb_prediction = int(nb_spam_probability >= NB_THRESHOLD)
    lr_prediction = int(lr_spam_probability >= LR_THRESHOLD)

    # Confidence of the selected class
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

    # Content analysis
    content_findings = analyze_email(email_text)

    # Sender analysis
    sender_findings = analyze_sender(sender_email)

    # URL analysis
    urls = extract_urls(email_text)
    url_results = []
    url_findings = []

    for url in urls:
        warnings = analyze_url(url)
        url_findings.extend(warnings)

        url_results.append({
            "url": url,
            "warnings": warnings
        })

    # Overall risk calculation
    risk_score, risk_level = calculate_risk(
        content_findings,
        sender_findings,
        url_findings,
        nb_prediction,
        lr_prediction,
        nb_spam_probability,
        lr_spam_probability
    )

    # Combine the machine-learning output and security checks into one
    # user-facing verdict. The existing risk analyzer remains unchanged.
    if risk_level == "HIGH RISK":
        combined_verdict = "SUSPICIOUS EMAIL"
        verdict_explanation = (
            "Multiple suspicious signals were detected. Do not click links "
            "or share credentials; verify the sender through an independent channel."
        )
    elif risk_level == "MEDIUM RISK":
        combined_verdict = "REVIEW CAREFULLY"
        verdict_explanation = (
            "Some suspicious signals were detected. Verify the sender and "
            "message independently before taking action."
        )
    else:
        combined_verdict = "NO STRONG SUSPICIOUS INDICATORS"
        verdict_explanation = (
            "The current checks found few suspicious signals. This does not "
            "guarantee that the email is safe."
        )

    if nb_prediction == lr_prediction:
        model_agreement = (
            "Both machine-learning models agree: "
            + ("SPAM." if nb_prediction == 1 else "LEGITIMATE.")
        )
    else:
        model_agreement = (
            "The machine-learning models disagree. The combined verdict also "
            "considers content, sender, URL, and probability signals."
        )

    return {
        "sender": sender_email,
        "email": email_text,

        "nb_prediction": nb_prediction,
        "lr_prediction": lr_prediction,

        "nb_spam_probability": nb_spam_probability * 100,
        "lr_spam_probability": lr_spam_probability * 100,

        "nb_confidence": nb_confidence,
        "lr_confidence": lr_confidence,

        "content_findings": content_findings,
        "sender_findings": sender_findings,

        "urls": urls,
        "url_results": url_results,
        "url_findings": url_findings,

        "risk_score": risk_score,
        "risk_level": risk_level,
        "combined_verdict": combined_verdict,
        "verdict_explanation": verdict_explanation,
        "model_agreement": model_agreement,

        "timestamp": datetime.now().strftime(
            "%d %b %Y, %I:%M %p"
        )
    }


# ==========================================================
# 6. SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🛡️ InboxGuard</div>
        <div class="sidebar-subtitle">
            AI-Powered Email Security Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="nav-heading">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="nav-item nav-active">
        📩 &nbsp; Email Analysis
    </div>
    <div class="nav-item">
        🤖 &nbsp; Machine Learning
    </div>
    <div class="nav-item">
        🔍 &nbsp; Security Intelligence
    </div>
    <div class="nav-item">
        📊 &nbsp; Analysis History
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="nav-heading">AI MODEL STATUS</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="model-status">
        ● Naive Bayes — Loaded
    </div>
    <div class="model-status">
        ● Logistic Regression — Loaded
    </div>
    <div class="model-status">
        ● TF-IDF Vectorizer — Loaded
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("INBOXGUARD SECURITY SYSTEM")
    st.caption("Version 1.0.0")


# ==========================================================
# 7. MAIN HEADER
# ==========================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown("""
    <div class="header-title">
        🛡️ InboxGuard
    </div>
    <div class="header-description">
        AI-Powered Email Spam Detection & Security Intelligence
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown("""
    <div style="text-align:right;padding-top:10px">
        <span class="system-status">
            <span class="status-dot"></span>
            SYSTEM OPERATIONAL
        </span>
    </div>
    """, unsafe_allow_html=True)

st.divider()


# ==========================================================
# 8. EMAIL SCANNER
# ==========================================================

st.markdown(
    '<div class="section-title">📩 Email Security Scanner</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Analyze email content, sender identity, URLs and spam probability.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

with st.form("email_analysis_form"):

    sender_email = st.text_input(
        "Sender Email Address",
        placeholder="example@domain.com"
    )

    email_subject = st.text_input(
        "Email Subject",
        placeholder="e.g. Monthly Payment Confirmation"
    )

    email_body = st.text_area(
        "Email Body",
        height=190,
        placeholder=(
            "Paste the email message body here...\n\n"
            "Include the message text and any URLs."
        )
    )

    submitted = st.form_submit_button(
        "🔍  Analyze Email",
        type="primary",
        use_container_width=True
    )

    if submitted:

        if not sender_email.strip() or not email_body.strip():
            st.warning(
                "Please enter the sender email address and email body."
            )

        else:
            with st.spinner(
                "Running machine learning and security analysis..."
            ):
                try:
                    result = perform_analysis(
                        sender_email.strip(),
                        email_subject.strip(),
                        email_body.strip()
                    )

                    st.session_state.analysis_result = result

                    st.session_state.analysis_history.insert(
                        0,
                        {
                            "Time": result["timestamp"],
                            "Sender": result["sender"],
                            "Naive Bayes": (
                                "SPAM"
                                if result["nb_prediction"] == 1
                                else "LEGITIMATE"
                            ),
                            "Logistic Regression": (
                                "SPAM"
                                if result["lr_prediction"] == 1
                                else "LEGITIMATE"
                            ),
                            "Risk Level": result["risk_level"],
                            "Risk Score": result["risk_score"]
                        }
                    )

                    st.session_state.analysis_history = (
                        st.session_state.analysis_history[:50]
                    )

                except Exception as error:
                    st.error(f"Email analysis failed: {error}")


# ==========================================================
# 9. ANALYSIS RESULTS
# ==========================================================

result = st.session_state.analysis_result

if result:

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Security Analysis Results</div>',
        unsafe_allow_html=True
    )

    st.caption(f"Analysis completed: {result['timestamp']}")

    risk_score = max(0, min(100, result["risk_score"]))
    risk_level = result["risk_level"]

    if risk_level == "HIGH RISK":
        risk_color = "#e11d48"
        badge_bg = "#fff1f2"
        badge_text = "#be123c"
        risk_message = (
            "High risk detected. Do not trust this email "
            "without independent verification."
        )

    elif risk_level == "MEDIUM RISK":
        risk_color = "#d97706"
        badge_bg = "#fffbeb"
        badge_text = "#b45309"
        risk_message = (
            "Exercise caution. Verify the sender and message "
            "before taking action."
        )

    else:
        risk_color = "#16a34a"
        badge_bg = "#f0fdf4"
        badge_text = "#15803d"
        risk_message = (
            "Few suspicious indicators detected. This does "
            "not guarantee that the email is safe."
        )

    # Final combined verdict: one clear conclusion based on the existing
    # risk score, model output, and explainable security checks.
    if risk_level == "HIGH RISK":
        st.error(
            "🚨 FINAL VERDICT: " + result["combined_verdict"]
            + "\n\n" + result["verdict_explanation"]
        )
    elif risk_level == "MEDIUM RISK":
        st.warning(
            "⚠️ FINAL VERDICT: " + result["combined_verdict"]
            + "\n\n" + result["verdict_explanation"]
        )
    else:
        st.success(
            "✅ FINAL VERDICT: " + result["combined_verdict"]
            + "\n\n" + result["verdict_explanation"]
        )

    st.caption(result["model_agreement"])

    # Result cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">OVERALL SECURITY RISK</div>
            <div class="result-value" style="color:{risk_color}">
                {risk_score}<span style="font-size:17px">/100</span>
            </div>
            <span class="risk-badge"
                style="background:{badge_bg};color:{badge_text}">
                {html.escape(risk_level)}
            </span>
            <div class="risk-bar">
                <div class="risk-fill"
                    style="width:{risk_score}%;background:{risk_color}">
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    nb_label = (
        "SPAM" if result["nb_prediction"] == 1 else "LEGITIMATE"
    )
    nb_color = (
        "#e11d48" if result["nb_prediction"] == 1 else "#16a34a"
    )

    with col2:
        st.markdown(f"""
        <div class="result-card result-card-blue">
            <div class="result-label">NAIVE BAYES</div>
            <div class="result-value" style="color:{nb_color}">
                {nb_label}
            </div>
            <div class="result-detail">
                Spam probability:
                <strong>{result["nb_spam_probability"]:.2f}%</strong>
            </div>
            <div class="result-detail">
                Prediction confidence:
                <strong>{result["nb_confidence"]:.2f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    lr_label = (
        "SPAM" if result["lr_prediction"] == 1 else "LEGITIMATE"
    )
    lr_color = (
        "#e11d48" if result["lr_prediction"] == 1 else "#16a34a"
    )

    with col3:
        st.markdown(f"""
        <div class="result-card result-card-purple">
            <div class="result-label">LOGISTIC REGRESSION</div>
            <div class="result-value" style="color:{lr_color}">
                {lr_label}
            </div>
            <div class="result-detail">
                Spam probability:
                <strong>{result["lr_spam_probability"]:.2f}%</strong>
            </div>
            <div class="result-detail">
                Prediction confidence:
                <strong>{result["lr_confidence"]:.2f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Detailed analysis tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🤖 Machine Learning",
        "📧 Content Security",
        "👤 Sender Security",
        "🔗 URL Security"
    ])

    # TAB 1: MACHINE LEARNING
    with tab1:

        st.subheader("Machine Learning Analysis")

        ml_col1, ml_col2 = st.columns(2)

        with ml_col1:
            st.markdown("### Naive Bayes")
            st.metric("Classification", nb_label)
            st.metric(
                "Spam Probability",
                f"{result['nb_spam_probability']:.2f}%"
            )
            st.metric(
                "Prediction Confidence",
                f"{result['nb_confidence']:.2f}%"
            )
            st.caption(
                f"Classification threshold: {NB_THRESHOLD:.2f}"
            )

        with ml_col2:
            st.markdown("### Logistic Regression")
            st.metric("Classification", lr_label)
            st.metric(
                "Spam Probability",
                f"{result['lr_spam_probability']:.2f}%"
            )
            st.metric(
                "Prediction Confidence",
                f"{result['lr_confidence']:.2f}%"
            )
            st.caption(
                f"Classification threshold: {LR_THRESHOLD:.2f}"
            )

        if result["nb_prediction"] != result["lr_prediction"]:
            st.warning(
                "The two models disagree on this email. "
                "Review the security indicators carefully."
            )
        else:
            st.info(
                "Both machine learning models agree on the classification."
            )

        st.caption(
            "Model probabilities are estimates, not proof of maliciousness."
        )

    # TAB 2: CONTENT SECURITY
    with tab2:

        st.subheader("Email Content Security")

        findings = result["content_findings"]

        st.metric(
            "Suspicious Content Indicators",
            len(findings)
        )

        if findings:
            for finding in findings:
                category = html.escape(str(finding["category"]))
                keyword = html.escape(str(finding["keyword"]))

                st.markdown(f"""
                <div class="finding-card">
                    <strong>{category}</strong><br>
                    Suspicious keyword: <strong>{keyword}</strong>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="safe-card">
                ✓ No suspicious email keywords detected.
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        st.markdown("#### Original Email Content")

        with st.expander("View analyzed email"):
            st.text(result["email"])

    # TAB 3: SENDER SECURITY
    with tab3:

        st.subheader("Sender Security Analysis")

        st.markdown(
            f"**Sender:** `{html.escape(result['sender'])}`"
        )

        sender_findings = result["sender_findings"]

        st.metric(
            "Sender Security Warnings",
            len(sender_findings)
        )

        if sender_findings:
            for finding in sender_findings:
                st.warning(str(finding))
        else:
            st.markdown("""
            <div class="safe-card">
                ✓ No suspicious sender patterns detected.
            </div>
            """, unsafe_allow_html=True)

        st.info(
            "Sender-domain checks are heuristic. They do not "
            "authenticate the sender or verify email headers."
        )

    # TAB 4: URL SECURITY
    with tab4:

        st.subheader("URL Security Analysis")

        url_results = result["url_results"]

        st.metric("URLs Detected", len(url_results))
        st.metric(
            "URL Security Warnings",
            len(result["url_findings"])
        )

        if url_results:
            for index, item in enumerate(url_results, start=1):
                safe_url = html.escape(str(item["url"]))

                st.markdown(
                    f"**URL {index}:** `{safe_url}`"
                )

                if item["warnings"]:
                    for warning in item["warnings"]:
                        st.warning(str(warning))
                else:
                    st.success(
                        "No suspicious URL patterns detected."
                    )

                st.divider()
        else:
            st.info("No URLs detected in this email.")

        st.caption(
            "URL pattern checks do not establish whether a website "
            "is genuinely safe or malicious."
        )


# ==========================================================
# 10. ANALYSIS HISTORY
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-title">📚 Recent Analysis History</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Review emails analyzed during the current application session.'
    '</div>',
    unsafe_allow_html=True
)

history = st.session_state.analysis_history

if history:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Analysis History",
        data=csv_data,
        file_name="inboxguard_analysis_history.csv",
        mime="text/csv"
    )

else:
    st.info(
        "No analysis history available. Analyze an email to get started."
    )


# ==========================================================
# 11. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    🛡️ <strong>InboxGuard</strong><br>
    AI-Powered Email Spam Detection & Security Analysis<br>
    Built with Python, Scikit-learn, NLP and Streamlit
</div>
""", unsafe_allow_html=True)
