# InboxGuard – AI-Powered Email Spam Detection System

InboxGuard is a machine-learning-based email security application that detects spam and suspicious emails using Natural Language Processing (NLP), classification algorithms, and explainable security analysis.

The system combines machine learning predictions with content analysis, sender-domain checks, URL inspection, and an overall risk assessment to help users identify potentially dangerous emails.

## Features

- **Machine Learning Classification:** Uses Multinomial Naive Bayes and Logistic Regression to classify emails as Spam or Legitimate.
- **Natural Language Processing:** Cleans and preprocesses email text using NLTK.
- **Email Content Analysis:** Identifies suspicious keywords associated with urgency, financial threats, credential requests, prizes, and suspicious actions.
- **Sender Security Analysis:** Checks sender addresses for suspicious domain patterns and possible brand impersonation.
- **URL Security Analysis:** Detects potentially suspicious URL patterns, including IP-based URLs, shortened links, and suspicious domain keywords.
- **Combined Security Verdict:** Combines model predictions and security indicators to produce an overall verdict.
- **Risk Assessment:** Calculates a risk score from 0 to 100 and categorizes emails as Low, Medium, or High Risk.
- **Interactive Dashboard:** Provides a Streamlit interface for email analysis and detailed security results.
- **Email Analysis History:** Maintains analysis history within the application session.
- **CSV Export:** Allows users to download analysis history.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset processing and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms and evaluation |
| NLTK | Natural Language Processing |
| TF-IDF | Text feature extraction |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization and loading |
| BeautifulSoup | HTML content processing |
| Unittest | Automated testing |

## Machine Learning Models

InboxGuard uses two classification algorithms:

### 1. Multinomial Naive Bayes
A probabilistic classification algorithm commonly used for text classification tasks.

### 2. Logistic Regression
A supervised classification algorithm used to estimate the probability that an email belongs to the spam class.

Both models use TF-IDF features with a maximum of 5,000 features.

## Dataset

The project uses the Apache SpamAssassin Public Mail Corpus.

Dataset source:

https://spamassassin.apache.org/old/publiccorpus/

Dataset processing:

- Original emails collected: 4,650
- Duplicate records removed: 120
- Cleaned original emails: 4,530
- Additional legitimate training examples: 120
- Additional legitimate examples are included only in the training data.

The original dataset contains legitimate and spam email examples.

## Model Performance

The following results were obtained from a held-out test set using the project's latest training configuration.

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 95.81% | 96.47% |
| Spam Precision | 98.21% | 98.81% |
| Spam Recall | 91.14% | 92.24% |
| Spam F1-Score | 94.54% | 95.42% |
| False Positives | 6 | 4 |
| False Negatives | 32 | 28 |

Logistic Regression achieved the better overall results in this evaluation.

*Note: These are results on the held-out test portion of the SpamAssassin-based dataset. They do not guarantee the same performance on real-world emails.*

## Security Analysis

InboxGuard uses multiple analysis layers.

### Email Content Analysis
Checks for suspicious indicators such as:
- Urgent requests
- Financial threats
- Password and credential requests
- Prize and reward claims
- Suspicious actions

### Sender Security Analysis
Checks for:
- Suspicious sender-domain keywords
- Possible trusted-brand impersonation
- Lookalike domain patterns

### URL Security Analysis
Checks for:
- IP-address-based URLs
- URL shorteners
- Suspicious URL keywords
- Suspicious domain patterns
- Unusual URL structures

These checks are heuristic indicators and do not independently authenticate senders or prove that a website is malicious.

## Overall Risk Assessment

InboxGuard calculates a risk score from 0 to 100.

| Risk Score | Risk Level |
|---|---|
| 0–29 | Low Risk |
| 30–59 | Medium Risk |
| 60–100 | High Risk |

The final verdict is based on the calculated risk level:

- **Low Risk:** No strong suspicious indicators.
- **Medium Risk:** Review carefully.
- **High Risk:** Suspicious email.

The risk score is a heuristic assessment, not a calibrated probability of malicious activity.

## Project Structure

```text
InboxGuard/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── extracted/
│   └── processed/
│       ├── emails.csv
│       ├── clean_emails.csv
│       ├── preprocessed_emails.csv
│       └── legitimate_emails.csv
│
├── src/
│   ├── extract_dataset.py
│   ├── process_emails.py
│   ├── analyze_dataset.py
│   ├── clean_dataset.py
│   ├── preprocess_text.py
│   ├── train_model.py
│   ├── predict_email.py
│   ├── email_analyzer.py
│   ├── sender_analyzer.py
│   ├── url_analyzer.py
│   ├── risk_analyzer.py
│   │
│   └── models/
│       ├── naive_bayes_model.pkl
│       ├── logistic_regression_model.pkl
│       ├── tfidf_vectorizer.pkl
│       └── thresholds.json
│
└── tests/
    ├── test_email_analyzer.py
    ├── test_risk_analyzer.py
    ├── test_sender_analyzer.py
    └── test_url_analyzer.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd InboxGuard
```

### 2. Create a Virtual Environment

```bash
py -m venv .venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 5. Download NLTK Resources

Run:

```bash
py -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 6. Launch the Application

```bash
py -m streamlit run app.py
```

The application will open in your browser, usually at:

http://localhost:8501

## Running Automated Tests

Run the following command from the project root:

```bash
py -m unittest discover -s tests -v
```

Current test results:

- Total tests: 25
- Passed: 25
- Failed: 0

## Future Improvements

- Improve detection of previously unseen spam and phishing patterns.
- Add email-header authentication checks such as SPF, DKIM, and DMARC.
- Introduce more advanced NLP models.
- Improve URL reputation analysis through trusted threat-intelligence sources.
- Add model explainability and feature-importance visualizations.
- Add a database for persistent email analysis history.
- Deploy the application to a cloud platform.

## Disclaimer

InboxGuard is an educational machine learning and email-security project. Its predictions and heuristic checks are intended to assist users, not replace professional security tools. A Low Risk result does not guarantee that an email is safe. Always verify unexpected requests through trusted, independent channels.

## Author

**Harsh Kheni**

AI/ML Project – Email Spam Detection and Security Analysis

Built using Python, Machine Learning, NLP, Scikit-learn, and Streamlit.