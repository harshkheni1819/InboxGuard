import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "emails.csv"

# Load the dataset
df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 emails:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate emails:")
print(df.duplicated(subset=["subject", "body"]).sum())

print("\nEmail label distribution:")
print(df["label"].value_counts())

print("\nAverage email body length:")
print(df["body"].astype(str).str.len().mean())