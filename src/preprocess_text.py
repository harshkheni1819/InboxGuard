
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

# NLTK datasets bundled in the GitHub repository.
NLTK_DATA_DIR = PROJECT_ROOT / "nltk_data"

# Private runtime directory owned by the application user.
PRIVATE_NLTK_DATA_DIR = Path.home() / ".inboxguard_nltk_data"

STOPWORDS_SOURCE = (
    NLTK_DATA_DIR / "corpora" / "stopwords" / "english"
)

WORDNET_SOURCE = (
    NLTK_DATA_DIR / "corpora" / "wordnet" / "data.noun"
)

# Verify bundled datasets.
if not STOPWORDS_SOURCE.is_file():
    raise RuntimeError(
        "Bundled NLTK stopwords dataset is missing."
    )

if not WORDNET_SOURCE.is_file():
    raise RuntimeError(
        "Bundled NLTK WordNet dataset is missing."
    )


def secure_nltk_permissions(directory):
    """
    Restrict access to every directory and file so NLTK
    does not reject the resources as writable by others.
    """

    directory = Path(directory)

    # Secure nested directories and files.
    for current_path in directory.rglob("*"):
        if current_path.is_dir():
            os.chmod(current_path, 0o700)
        elif current_path.is_file():
            os.chmod(current_path, 0o600)

    # Secure the top-level directory last.
    os.chmod(directory, 0o700)


# Create the private directory.
PRIVATE_NLTK_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Copy the bundled datasets into the private directory.
# This also refreshes any incomplete or outdated copy.
shutil.copytree(
    NLTK_DATA_DIR,
    PRIVATE_NLTK_DATA_DIR,
    dirs_exist_ok=True
)

# Secure all copied directories and files.
secure_nltk_permissions(PRIVATE_NLTK_DATA_DIR)

# Add the private directory to NLTK's search path.
private_nltk_path = str(PRIVATE_NLTK_DATA_DIR)

if private_nltk_path in nltk.data.path:
    nltk.data.path.remove(private_nltk_path)

nltk.data.path.insert(0, private_nltk_path)

# Verify both resources.
nltk.data.find("corpora/stopwords")
nltk.data.find("corpora/wordnet")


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

    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    print("Preprocessing email subjects...")
    df["subject"] = df["subject"].apply(preprocess_text)

    print("Preprocessing email bodies...")
    df["body"] = df["body"].apply(preprocess_text)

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
