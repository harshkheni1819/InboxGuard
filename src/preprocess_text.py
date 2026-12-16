
import re
import os
import tempfile
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "clean_emails.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "preprocessed_emails.csv"
)




# ============================================================
# NLTK RESOURCE SETUP
# ============================================================

# Use the user's private home directory instead of /tmp.
NLTK_DATA_DIR = Path.home() / "nltk_data"

NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Restrict directory permissions (owner only).
os.chmod(NLTK_DATA_DIR, 0o700)

# Register the directory with NLTK.
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))


def ensure_nltk_resource(resource, package):
    """
    Check whether an NLTK resource exists.
    Download it only if missing.
    """

    try:
        nltk.data.find(resource)
        return

    except LookupError:
        print(f"Downloading NLTK resource: {package}")

    downloaded = nltk.download(
        package,
        download_dir=str(NLTK_DATA_DIR),
        quiet=True
    )

    if not downloaded:
        raise RuntimeError(
            f"NLTK download failed: {package}"
        )

    try:
        nltk.data.find(resource)

    except LookupError as error:
        raise RuntimeError(
            f"NLTK resource is still unavailable: {package}"
        ) from error


# Ensure required resources exist.
ensure_nltk_resource("corpora/stopwords", "stopwords")
ensure_nltk_resource("corpora/wordnet", "wordnet")


# ============================================================
# NLP CONFIGURATION
# ============================================================

STOP_WORDS = set(stopwords.words("english"))

IMPORTANT_WORDS = {
    "won",
    "win",
    "free",
    "prize",
    "urgent",
    "claim",
    "click",
    "offer",
    "money",
    "account",
    "password",
    "bank",
    "verify",
    "refund",
    "login",
    "security",
    "confirm",
    "not",
    "no",
    "never",
}

STOP_WORDS = STOP_WORDS - IMPORTANT_WORDS

LEMMATIZER = WordNetLemmatizer()



# ============================================================
# NLP CONFIGURATION
# ============================================================

STOP_WORDS = set(stopwords.words("english"))

IMPORTANT_WORDS = {
    "won",
    "win",
    "free",
    "prize",
    "urgent",
    "claim",
    "click",
    "offer",
    "money",
    "account",
    "password",
    "bank",
    "verify",
    "refund",
    "login",
    "security",
    "confirm",
    "not",
    "no",
    "never",
}

STOP_WORDS = STOP_WORDS - IMPORTANT_WORDS

LEMMATIZER = WordNetLemmatizer()


# Check required resources
ensure_nltk_resource("corpora/stopwords", "stopwords")
ensure_nltk_resource("corpora/wordnet", "wordnet")


# ============================================================
# NLP CONFIGURATION
# ============================================================

STOP_WORDS = set(stopwords.words("english"))

# Preserve important words that can indicate spam.
IMPORTANT_WORDS = {
    "won",
    "win",
    "free",
    "prize",
    "urgent",
    "claim",
    "click",
    "offer",
    "money",
    "account",
    "password",
    "bank",
    "verify",
    "refund",
    "login",
    "security",
    "confirm",
    "not",
    "no",
    "never",
}

# Remove important spam-related words from stopwords.
STOP_WORDS = STOP_WORDS - IMPORTANT_WORDS

LEMMATIZER = WordNetLemmatizer()


# ============================================================
# TEXT PREPROCESSING FUNCTIONS
# ============================================================

def convert_to_lowercase(text):
    """Convert text to lowercase."""

    if not isinstance(text, str):
        return ""

    return text.lower()


def remove_special_characters(text):
    """Remove special characters while preserving spaces."""

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text):
    """Split text into individual words."""

    return text.split()


def remove_stopwords(tokens):
    """Remove common English words except important spam words."""

    return [
        word for word in tokens
        if word not in STOP_WORDS
    ]


def lemmatize_tokens(tokens):
    """Convert words into their base forms."""

    return [
        LEMMATIZER.lemmatize(word)
        for word in tokens
    ]


def preprocess_text(text):
    """
    Complete text preprocessing pipeline.

    Steps:
    1. Convert to lowercase.
    2. Remove special characters.
    3. Tokenize.
    4. Remove stopwords.
    5. Lemmatize.
    """

    text = convert_to_lowercase(text)

    text = remove_special_characters(text)

    tokens = tokenize_text(text)

    tokens = remove_stopwords(tokens)

    tokens = lemmatize_tokens(tokens)

    return " ".join(tokens)


# ============================================================
# DATASET PREPROCESSING
# ============================================================

def process_dataset():
    """Preprocess subject and body columns in the email dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["subject", "body"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    print("Starting email text preprocessing...")

    df["subject"] = df["subject"].fillna("").apply(preprocess_text)

    df["body"] = df["body"].fillna("").apply(preprocess_text)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing completed successfully!")

    print(f"Total emails processed: {len(df)}")

    print(f"Output saved to: {OUTPUT_FILE}")

    return df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    process_dataset()
