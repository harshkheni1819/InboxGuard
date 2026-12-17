
import os
import re
import shutil
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_emails.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_emails.csv"


# ============================================================
# NLTK RESOURCE SETUP
# ============================================================

# Original NLTK datasets bundled inside the project.
NLTK_DATA_DIR = PROJECT_ROOT / "nltk_data"

# Private directory owned by the app user.
PRIVATE_NLTK_DATA_DIR = Path.home() / ".inboxguard_nltk_data"

# Check that the bundled datasets exist.
STOPWORDS_SOURCE = (
    NLTK_DATA_DIR / "corpora" / "stopwords" / "english"
)

WORDNET_SOURCE = (
    NLTK_DATA_DIR / "corpora" / "wordnet" / "data.noun"
)

if not STOPWORDS_SOURCE.is_file():
    raise RuntimeError(
        "Bundled NLTK stopwords dataset is missing. "
        "Expected: nltk_data/corpora/stopwords/english"
    )

if not WORDNET_SOURCE.is_file():
    raise RuntimeError(
        "Bundled NLTK WordNet dataset is missing. "
        "Expected: nltk_data/corpora/wordnet/data.noun"
    )

# Check whether the private copy is complete.
PRIVATE_STOPWORDS = (
    PRIVATE_NLTK_DATA_DIR / "corpora" / "stopwords" / "english"
)

PRIVATE_WORDNET = (
    PRIVATE_NLTK_DATA_DIR / "corpora" / "wordnet" / "data.noun"
)

# Copy bundled datasets into the private directory when needed.
if not PRIVATE_STOPWORDS.is_file() or not PRIVATE_WORDNET.is_file():
    shutil.copytree(
        NLTK_DATA_DIR,
        PRIVATE_NLTK_DATA_DIR,
        dirs_exist_ok=True
    )

# Ensure the private directory exists and restrict its permissions.
PRIVATE_NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
os.chmod(PRIVATE_NLTK_DATA_DIR, 0o700)

# Tell NLTK to search the private directory first.
private_nltk_path = str(PRIVATE_NLTK_DATA_DIR)

if private_nltk_path not in nltk.data.path:
    nltk.data.path.insert(0, private_nltk_path)

# Verify that NLTK can load both resources.
nltk.data.find("corpora/stopwords")
nltk.data.find("corpora/wordnet")


# ============================================================
# NLP CONFIGURATION
# ============================================================

STOP_WORDS = set(stopwords.words("english"))

# Important words that should not be removed during preprocessing.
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
    return str(text).lower()


def remove_special_characters(text):
    """Remove special characters and extra spaces."""
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_text(text):
    """Split text into individual words."""
    return text.split()


def remove_stopwords(tokens):
    """Remove common English stopwords."""
    return [
        word for word in tokens
        if word not in STOP_WORDS
    ]


def lemmatize_tokens(tokens):
    """Convert words to their base form."""
    return [
        LEMMATIZER.lemmatize(word)
        for word in tokens
    ]


def preprocess_text(text):
    """
    Apply complete text preprocessing:
    1. Convert to lowercase.
    2. Remove special characters.
    3. Tokenize text.
    4. Remove stopwords while preserving important words.
    5. Apply lemmatization.
    6. Join tokens back into a string.
    """

    if pd.isna(text):
        return ""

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
    """Preprocess the email dataset and save the output."""

    print("Loading email dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["subject", "body"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing "
                "from the input dataset."
            )

    print(f"Original dataset size: {len(df)}")

    # Handle missing subject and body values.
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    print("Preprocessing email subjects...")
    df["subject"] = df["subject"].apply(preprocess_text)

    print("Preprocessing email bodies...")
    df["body"] = df["body"].apply(preprocess_text)

    # Create the output directory if it does not exist.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing completed successfully!")
    print(f"Processed dataset size: {len(df)}")
    print(f"Saved file: {OUTPUT_FILE}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    process_dataset()
