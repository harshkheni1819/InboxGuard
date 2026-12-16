import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "emails.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "clean_emails.csv"


def clean_dataset():

    # Load original dataset
    df = pd.read_csv(INPUT_FILE)

    print("Original records:", len(df))

    # Step 1: Handle missing values
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    # Step 2: Combine subject and body
    df["text"] = (
        df["subject"].astype(str) + " " +
        df["body"].astype(str)
    ).str.strip()

    # Step 3: Remove emails with no meaningful text
    df = df[df["text"].str.strip() != ""].copy()

    # Step 4: Create normalized text for duplicate detection
    df["normalized_text"] = (
        df["text"]
        .str.lower()
        .str.split()
        .str.join(" ")
    )

    # Step 5: Identify identical emails with conflicting labels
    label_counts = df.groupby("normalized_text")["label"].nunique()

    conflicting_texts = label_counts[label_counts > 1].index

    print("Conflicting duplicate groups:", len(conflicting_texts))

    # Remove ambiguous groups so the model doesn't learn
    # contradictory labels for identical email text.
    df = df[~df["normalized_text"].isin(conflicting_texts)].copy()

    # Step 6: Remove remaining duplicate emails
    before_deduplication = len(df)

    df = df.drop_duplicates(
        subset="normalized_text",
        keep="first"
    )

    duplicates_removed = before_deduplication - len(df)

    # Step 7: Keep the final useful columns
    df = df[["subject", "body", "text", "label", "source"]]

    # Step 8: Save cleaned dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== CLEANING SUMMARY ==========")
    print("Final records:", len(df))
    print("Duplicates removed:", duplicates_removed)
    print("Ham emails:", (df["label"] == 0).sum())
    print("Spam emails:", (df["label"] == 1).sum())
    print("Missing values:")
    print(df.isnull().sum())
    print("\nClean dataset saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    clean_dataset()