
import tarfile
from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXTRACTED_DATA_DIR = PROJECT_ROOT / "data" / "extracted"


# Create extracted directory if it doesn't exist
EXTRACTED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# Dataset archives
ARCHIVES = [
    "20030228_easy_ham.tar.bz2",
    "20030228_hard_ham.tar.bz2",
    "20030228_spam.tar.bz2",
    "20050311_spam_2.tar.bz2",
]


def extract_archives():
    """Extract all downloaded email archives."""

    for archive_name in ARCHIVES:

        archive_path = RAW_DATA_DIR / archive_name

        if not archive_path.exists():
            print(f"File not found: {archive_name}")
            continue

        print(f"\nExtracting: {archive_name}")

        try:
            with tarfile.open(archive_path, "r:bz2") as archive:

                # Extract only regular files and directories.
                # Reject links and unsafe paths.
                members = []

                for member in archive.getmembers():

                    target = (EXTRACTED_DATA_DIR / member.name).resolve()

                    if not target.is_relative_to(EXTRACTED_DATA_DIR.resolve()):
                        continue

                    if member.isfile() or member.isdir():
                        members.append(member)

                archive.extractall(
                    path=EXTRACTED_DATA_DIR,
                    members=members,
                    filter="data"
                )

            print(f"Successfully extracted: {archive_name}")

        except (tarfile.TarError, OSError) as error:
            print(f"Extraction error: {error}")

    print("\nDataset extraction process completed!")


if __name__ == "__main__":
    extract_archives()
