# Phishing Email Detection System

A Python-based project for building a phishing email detection system using machine learning and email feature extraction.

## Project Structure

- `src/phishing_detection/`: source code for data processing, feature extraction, model training, and inference.
- `data/raw/`: raw email datasets and sources.
- `data/processed/`: cleaned and transformed datasets.
- `notebooks/`: exploratory analysis and model evaluation notebooks.

## Setup

1. Create a Python environment.
2. Install dependencies from `requirements.txt`.
3. Prepare email dataset files in `data/raw/`.
4. Run the preprocessing and training pipeline.

## Usage

Train the model with the included dataset:

```bash
C:/Python314/python.exe run_training.py --data data/raw/emails.csv --model models/phishing_detector.joblib
```

Predict a single email:

```bash
C:/Python314/python.exe run_predict.py --model models/phishing_detector.joblib --sender "support@bankexample.com" --subject "Verify your account" --body "Click here to verify your account: https://bankexample.com/login"
```

Predict a batch of emails from a CSV file and save results:

```bash
C:/Python314/python.exe run_predict_batch.py --model models/phishing_detector.joblib --input-csv data/raw/emails.csv --output-csv data/processed/predictions.csv
```

If you want to classify your own data, make sure the CSV includes these columns:

- `sender`
- `subject`
- `email_body`
- `label` (for training only; use `0` for legitimate, `1` for phishing)

The batch prediction script writes class predictions and `prob_legit` / `prob_phishing` probabilities to the output CSV.

## Web App

Start the Streamlit app with:

```bash
C:/Python314/python.exe -m streamlit run app.py
```

Open the URL shown in the terminal to use the web interface for single or batch email classification.

## Sample Dataset Schema

The CSV file should include these columns:

- `sender`
- `subject`
- `email_body`
- `label` (1 for phishing, 0 for legitimate)
