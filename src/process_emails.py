
import csv
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bs4 import BeautifulSoup


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "emails.csv"


# Folder name and corresponding label
DATASET_FOLDERS = {
    "easy_ham": 0,
    "hard_ham": 0,
    "spam": 1,
    "spam_2": 1,
}


def extract_text_from_email(message):
    """Extract readable text from an email message."""

    text_parts = []
    html_parts = []

    if message.is_multipart():

        for part in message.walk():

            if part.get_content_disposition() == "attachment":
                continue

            content_type = part.get_content_type()

            if content_type not in ["text/plain", "text/html"]:
                continue

            try:
                content = part.get_content()

                if isinstance(content, bytes):
                    content = content.decode(
                        "utf-8", errors="replace"
                    )

                if content_type == "text/plain":
                    text_parts.append(str(content))

                elif content_type == "text/html":
                    html_parts.append(str(content))

            except (LookupError, UnicodeError, ValueError):
                continue

    else:
        try:
            content = message.get_content()

            if isinstance(content, bytes):
                content = content.decode(
                    "utf-8", errors="replace"
                )

            if message.get_content_type() == "text/html":
                html_parts.append(str(content))
            else:
                text_parts.append(str(content))

        except (LookupError, UnicodeError, ValueError):
            pass

    # Prefer plain text, use HTML only if plain text is unavailable
    if not text_parts and html_parts:
        for html in html_parts:
            soup = BeautifulSoup(html, "html.parser")
            text_parts.append(soup.get_text(separator=" "))

    return " ".join(text_parts)


def read_email(file_path):
    """Read one email and extract its subject and body."""

    try:
        with open(file_path, "rb") as file:
            message = BytesParser(
                policy=policy.default
            ).parse(file)

        subject = str(message.get("subject", ""))
        body = extract_text_from_email(message)

        return subject.strip(), body.strip()

    except (OSError, ValueError, LookupError) as error:
        print(f"Could not read {file_path.name}: {error}")
        return None


def process_dataset():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    emails = []

    total_files = 0
    skipped_files = 0

    for folder_name, label in DATASET_FOLDERS.items():

        folder_path = EXTRACTED_DIR / folder_name

        if not folder_path.exists():
            print(f"Folder not found: {folder_name}")
            continue

        print(f"\nProcessing: {folder_name}")

        for file_path in folder_path.rglob("*"):

            if not file_path.is_file():
                continue

            total_files += 1

            result = read_email(file_path)

            if result is None:
                skipped_files += 1
                continue

            subject, body = result

            if not subject and not body:
                skipped_files += 1
                continue

            emails.append({
                "subject": subject,
                "body": body,
                "label": label,
                "source": folder_name,
            })

    # Save structured dataset
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "subject",
                "body",
                "label",
                "source"
            ]
        )

        writer.writeheader()
        writer.writerows(emails)

    ham_count = sum(
        email["label"] == 0 for email in emails
    )

    spam_count = sum(
        email["label"] == 1 for email in emails
    )

    print("\n========== DATASET SUMMARY ==========")
    print(f"Total files found: {total_files}")
    print(f"Processed emails: {len(emails)}")
    print(f"Skipped files: {skipped_files}")
    print(f"Ham emails: {ham_count}")
    print(f"Spam emails: {spam_count}")
    print(f"Saved dataset: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_dataset()
