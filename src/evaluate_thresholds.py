
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "preprocessed_emails.csv"
)


# Load dataset
df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["text"]).copy()

df = df[df["text"].str.strip() != ""]

X = df["text"]
y = df["label"]


# Reserve a final test set
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)


# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_val_tfidf = vectorizer.transform(X_val)


# Train Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)


# Get spam probabilities
spam_probabilities = model.predict_proba(X_val_tfidf)[:, 1]


# Evaluate different thresholds
thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

print("\n========== THRESHOLD EVALUATION ==========")

for threshold in thresholds:

    predictions = (spam_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    accuracy = (tn + tp) / (tn + fp + fn + tp)

    print(f"\nThreshold: {threshold:.2f}")

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(f"Precision: {precision * 100:.2f}%")

    print(f"Spam Recall: {recall * 100:.2f}%")

    print("False Positives:", fp)

    print("False Negatives:", fn)

    print("True Positives:", tp)

    print("True Negatives:", tn)


print("\nThreshold evaluation completed.")
