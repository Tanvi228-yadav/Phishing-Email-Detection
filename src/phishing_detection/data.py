import os
import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """Load raw email data from a CSV file."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    return pd.read_csv(csv_path)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess raw email data and clean text columns."""
    df = df.copy()
    if "email_body" in df.columns:
        df["email_body"] = df["email_body"].fillna("").astype(str)
    if "subject" in df.columns:
        df["subject"] = df["subject"].fillna("").astype(str)
    if "sender" in df.columns:
        df["sender"] = df["sender"].fillna("").astype(str)
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
    return df
