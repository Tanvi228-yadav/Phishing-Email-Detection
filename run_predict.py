from src.phishing_detection.predict import predict_email, predict_from_file


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Predict whether an email is phishing or legitimate.")
    parser.add_argument("--model", type=str, default=os.path.join("models", "phishing_detector.joblib"))
    parser.add_argument("--input-csv", type=str, default=None, help="Optional CSV file with emails to classify.")
    parser.add_argument("--sender", type=str, help="Sender email address for a single email prediction.")
    parser.add_argument("--subject", type=str, default="", help="Email subject for a single email prediction.")
    parser.add_argument("--body", type=str, default="", help="Email body for a single email prediction.")
    args = parser.parse_args()

    if args.input_csv:
        result = predict_from_file(args.model, args.input_csv)
        print(result.to_string(index=False))
    else:
        if not args.sender:
            raise ValueError("Provide --sender for single email prediction or use --input-csv for batch predictions.")

        email_data = {
            "sender": args.sender,
            "subject": args.subject,
            "email_body": args.body,
        }
        result = predict_email(args.model, email_data)
        print(result)
