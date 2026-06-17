from src.phishing_detection.predict import predict_from_file

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Batch predict phishing emails from a CSV file.")
    parser.add_argument("--model", type=str, default=os.path.join("models", "phishing_detector.joblib"))
    parser.add_argument("--input-csv", type=str, default=os.path.join("data", "raw", "emails.csv"), help="CSV file with emails to classify.")
    parser.add_argument("--output-csv", type=str, default=os.path.join("data", "processed", "predictions.csv"), help="Output CSV path for predictions.")
    args = parser.parse_args()

    result = predict_from_file(args.model, args.input_csv)
    result.to_csv(args.output_csv, index=False)
    print(f"Saved batch predictions to {args.output_csv}")
