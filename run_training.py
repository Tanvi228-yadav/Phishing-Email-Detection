from src.phishing_detection.pipeline import run_pipeline


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Train phishing email detection model.")
    parser.add_argument("--data", type=str, default=os.path.join("data", "raw", "emails.csv"))
    parser.add_argument("--model", type=str, default=os.path.join("models", "phishing_detector.joblib"))
    args = parser.parse_args()

    metrics = run_pipeline(args.data, args.model)
    print(metrics)
