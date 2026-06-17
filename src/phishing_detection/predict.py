from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .model import load_model


def predict_email(model_path: str, email_data: Dict[str, str]) -> Dict[str, object]:
    model = load_model(model_path)
    df = pd.DataFrame([email_data])
    prediction = model.predict(df)
    probability = model.predict_proba(df)
    return {
        "prediction": int(prediction[0]),
        "probability": probability[0].tolist(),
    }


def predict_from_file(model_path: str, csv_path: str) -> pd.DataFrame:
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Email file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    model = load_model(model_path)
    predictions = model.predict(df[["email_body", "subject", "sender"]])
    probabilities = model.predict_proba(df[["email_body", "subject", "sender"]])
    result = df.copy()
    result["prediction"] = predictions
    result[["prob_legit", "prob_phishing"]] = probabilities
    return result


def predict_from_dataframe(model_path: str, df: pd.DataFrame) -> pd.DataFrame:
    model = load_model(model_path)
    input_df = df[["email_body", "subject", "sender"]].copy()
    predictions = model.predict(input_df)
    probabilities = model.predict_proba(input_df)

    result = df.copy()
    result["prediction"] = predictions
    result[["prob_legit", "prob_phishing"]] = probabilities
    return result
