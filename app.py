import streamlit as st
import pandas as pd

from src.phishing_detection.predict import predict_email, predict_from_dataframe

MODEL_PATH = "models/phishing_detector.joblib"

st.set_page_config(page_title="Phishing Email Detector", page_icon=":email:")
st.title("Phishing Email Detection")
st.write("Classify email text as phishing or legitimate using the trained model.")

model_path = st.text_input("Model file path", MODEL_PATH)
mode = st.radio("Choose input mode", ["Single email", "Batch CSV"])

if mode == "Single email":
    sender = st.text_input("Sender")
    subject = st.text_input("Subject")
    body = st.text_area("Email body")

    if st.button("Predict email"):
        if not sender.strip():
            st.error("Enter the sender email address.")
        elif not body.strip():
            st.error("Enter the email body for prediction.")
        else:
            result = predict_email(model_path, {"sender": sender, "subject": subject, "email_body": body})
            label = "Phishing" if result["prediction"] == 1 else "Legitimate"
            st.success(f"Prediction: {label}")
            st.write("Probability:", result["probability"])

else:
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())

        if st.button("Predict batch"):
            if not {"sender", "subject", "email_body"}.issubset(df.columns):
                st.error("CSV must contain sender, subject, and email_body columns.")
            else:
                result = predict_from_dataframe(model_path, df)
                st.write("Prediction results:")
                st.dataframe(result)
                csv = result.to_csv(index=False)
                st.download_button("Download predictions", csv, "predictions.csv", "text/csv")
