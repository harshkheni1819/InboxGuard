
import re
import pandas as pd
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_emails.csv"

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_emails.csv"


# ==========================================
# 2. NLP CONFIGURATION
# ==========================================

STOP_WORDS = set(stopwords.words("english"))

IMPORTANT_WORDS = {
    "won", "win", "free", "prize", "urgent",
    "claim", "click", "offer", "money", "account",
    "password", "bank", "verify", "refund", "login",
    "security", "confirm", "not", "no", "never"
}

STOP_WORDS.difference_update(IMPORTANT_WORDS)

lemmatizer = WordNetLemmatizer()


# ==========================================
# 3. TEXT PREPROCESSING FUNCTIONS
# ==========================================

def convert_to_lowercase(text):
    return text.lower()


def remove_special_characters(text):
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_text(text):
    return text.split()


def remove_stopwords(tokens):
    return [word for word in tokens if word not in STOP_WORDS]


def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]


# ==========================================
# 4. COMBINE ALL NLP OPERATIONS
# ==========================================

def preprocess_text(text):

    if not isinstance(text, str):
        return ""

    text = convert_to_lowercase(text)

    text = remove_special_characters(text)

    tokens = tokenize_text(text)

    tokens = remove_stopwords(tokens)

    tokens = lemmatize_tokens(tokens)

    return " ".join(tokens)


# ==========================================
# 5. PROCESS COMPLETE EMAIL DATASET
# ==========================================

def process_dataset():

    print("Loading cleaned email dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Original email records: {len(df)}")

    print("\nPreprocessing email subjects and bodies...")

    df["subject"] = df["subject"].fillna("").apply(preprocess_text)

    df["body"] = df["body"].fillna("").apply(preprocess_text)

    df["text"] = (
        df["subject"] + " " + df["body"]
    ).str.strip()

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print("\n========== PREPROCESSING SUMMARY ==========")

    print(f"Total processed emails: {len(df)}")

    print(f"Empty processed texts: {(df['text'].str.len() == 0).sum()}")

    print("\nLabel distribution:")

    print(df["label"].value_counts())

    print("\nPreprocessed dataset saved to:")

    print(OUTPUT_FILE)


# ==========================================
# 6. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    process_dataset()
