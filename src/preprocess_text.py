
import re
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

# Load NLTK datasets bundled inside the project.
NLTK_DATA_DIR = PROJECT_ROOT / "nltk_data"

if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))
print("========== NLTK CLOUD DEBUG ==========")
print("PROJECT_ROOT:", PROJECT_ROOT)
print("NLTK_DATA_DIR:", NLTK_DATA_DIR)
print("NLTK_DATA_DIR exists:", NLTK_DATA_DIR.exists())
print("Corpora directory exists:", (NLTK_DATA_DIR / "corpora").exists())
print("Stopwords directory exists:", (NLTK_DATA_DIR / "corpora" / "stopwords").exists())
print("English file exists:", (NLTK_DATA_DIR / "corpora" / "stopwords" / "english").exists())
print("WordNet directory exists:", (NLTK_DATA_DIR / "corpora" / "wordnet").exists())
print("NLTK search paths:", nltk.data.path)
print("======================================")

# Verify that required datasets are available.
for resource in ["corpora/stopwords", "corpora/wordnet"]:
    try:
        nltk.data.find(resource)
    except LookupError as error:
        raise RuntimeError(
            f"Required NLTK dataset is missing: {resource}. "
            "Check the nltk_data/corpora directory."
        ) from error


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

# Preserve important spam-related words.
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
    Complete email text preprocessing pipeline.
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
    """Preprocess subject and body columns."""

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

    df["subject"] = (
        df["subject"].fillna("").apply(preprocess_text)
    )

    df["body"] = (
        df["body"].fillna("").apply(preprocess_text)
    )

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
