import os

from .data import load_data, preprocess_data
from .model import evaluate_model, save_model, train_model


def run_pipeline(csv_path: str, model_path: str):
    df = load_data(csv_path)
    df = preprocess_data(df)
    if "label" not in df.columns:
        raise ValueError("Data must include a 'label' column for training.")

    X = df[["email_body", "subject", "sender"]]
    y = df["label"]
    model, X_test, y_test, y_pred = train_model(X, y)
    metrics = evaluate_model(y_test, y_pred)
    save_model(model, model_path)
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run phishing detection train pipeline.")
    parser.add_argument("--data", type=str, default=os.path.join("..", "data", "raw", "emails.csv"))
    parser.add_argument("--model", type=str, default=os.path.join("..", "models", "phishing_detector.joblib"))
    args = parser.parse_args()

    metrics = run_pipeline(args.data, args.model)
    print(metrics)
