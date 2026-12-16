# InboxGuard – AI-Powered Email Spam Detection System

**InboxGuard** is a machine-learning-based email security application that detects spam and suspicious emails using Natural Language Processing (NLP), classification algorithms, and explainable security analysis.

The system combines machine learning predictions with email content analysis, sender-domain checks, URL inspection, and an overall risk assessment to help users identify potentially dangerous emails.

## Features

- **Machine Learning Classification:** Uses Multinomial Naive Bayes and Logistic Regression to classify emails as Spam or Legitimate.
- **Natural Language Processing:** Cleans and preprocesses email text using NLTK.
- **Email Content Analysis:** Identifies suspicious keywords associated with urgency, financial threats, credential requests, prizes, and suspicious actions.
- **Sender Security Analysis:** Checks sender addresses for suspicious domain patterns and possible brand impersonation.
- **URL Security Analysis:** Detects potentially suspicious URL patterns, including IP-based URLs, shortened links, and suspicious domain keywords.
- **Combined Security Verdict:** Combines model predictions and security indicators to produce an overall verdict.
- **Risk Assessment:** Calculates a heuristic risk score from 0 to 100 and categorizes emails as Low, Medium, or High Risk.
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

The project uses the **Apache SpamAssassin Public Mail Corpus**.

Dataset source:  
https://spamassassin.apache.org/old/publiccorpus/

Dataset processing:

- Original emails collected: 4,650
- Duplicate records removed: 120
- Cleaned original emails: 4,530
- Additional legitimate training examples: 120
- Additional legitimate examples are included only in the training data.

The original dataset contains legitimate and spam email examples.

**Dataset note:** Raw archives, extracted emails, and generated processed datasets are excluded from the GitHub repository to keep it lightweight. The additional legitimate training examples are included.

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

Logistic Regression achieved better overall results in this evaluation.

*Note: These results are based on the held-out test portion of the SpamAssassin-based dataset. They do not guarantee the same performance on real-world emails.*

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

These checks are heuristic indicators. They do not independently authenticate senders or prove that a website is malicious.

## Overall Risk Assessment

InboxGuard calculates a heuristic risk score from 0 to 100.

| Risk Score | Risk Level |
|---|---|
| 0–29 | Low Risk |
| 30–59 | Medium Risk |
| 60–100 | High Risk |

The final verdict is based on the calculated risk level:

- **Low Risk:** No strong suspicious indicators.
- **Medium Risk:** Review carefully.
- **High Risk:** Suspicious email.

The risk score is a heuristic assessment, not a calibrated
