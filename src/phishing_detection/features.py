import re
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer


URL_PATTERN = re.compile(r"https?://[\w\-\.\?\&\=/]+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[\w\.-]+@[\w\.-]+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<\s*a\s+href|<\s*img|<\s*div|<\s*p", re.IGNORECASE)

FREE_EMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "live.com",
    "aol.com",
}

SUSPICIOUS_TOKENS = [
    "login",
    "verify",
    "account",
    "password",
    "bank",
    "update",
    "secure",
    "urgent",
    "immediately",
    "click",
    "confirm",
    "suspend",
    "payment",
    "invoice",
    "reset",
    "security",
]

URGENCY_TOKENS = ["urgent", "immediately", "asap", "now", "important"]
ATTACHMENT_TOKENS = ["attachment", "invoice", "receipt", "document"]


def count_urls(text: str) -> int:
    return len(URL_PATTERN.findall(text or ""))


def count_https_urls(text: str) -> int:
    return len(re.findall(r"https://[\w\-\.\?\&\=/]+", text or "", re.IGNORECASE))


def count_emails(text: str) -> int:
    return len(EMAIL_PATTERN.findall(text or ""))


def count_tokens(text: str, tokens: list[str]) -> int:
    text = (text or "").lower()
    return sum(text.count(token) for token in tokens)


def has_html(text: str) -> int:
    return int(bool(HTML_PATTERN.search(text or "")))


def extract_sender_domain(sender: str) -> str:
    match = re.search(r"@([\w\.-]+)", sender or "")
    return match.group(1).lower() if match else ""


def url_domains(text: str) -> list[str]:
    urls = URL_PATTERN.findall(text or "")
    domains = []
    for url in urls:
        try:
            domain = re.search(r"https?://([\w\.-]+)", url, re.IGNORECASE)
            if domain:
                domains.append(domain.group(1).lower())
        except Exception:
            continue
    return domains


def _prepare_dataframe(data: Any) -> pd.DataFrame:
    df = pd.DataFrame(data).copy()
    for column in ["email_body", "subject", "sender"]:
        df[column] = df.get(column, "").fillna("").astype(str)
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = _prepare_dataframe(df)
    df["body_length"] = df["email_body"].apply(len)
    df["subject_length"] = df["subject"].apply(len)
    df["url_count"] = df["email_body"].apply(count_urls)
    df["https_url_count"] = df["email_body"].apply(count_https_urls)
    df["email_address_count"] = df["email_body"].apply(count_emails)
    df["suspicious_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, SUSPICIOUS_TOKENS))
    df["urgent_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, URGENCY_TOKENS))
    df["attachment_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, ATTACHMENT_TOKENS))
    df["contains_html"] = df["email_body"].apply(has_html)
    df["sender_domain"] = df["sender"].apply(extract_sender_domain)
    df["sender_domain_length"] = df["sender_domain"].apply(len)
    df["sender_domain_is_free"] = df["sender_domain"].apply(lambda s: int(s in FREE_EMAIL_DOMAINS))
    df["subject_urgent"] = df["subject"].apply(lambda text: int(bool(re.search(r"\b(?:urgent|verify|confirm|action required|password|security)\b", text or "", re.IGNORECASE))))

    df["link_domain_mismatch"] = 0
    for idx, row in df.iterrows():
        sender_domain = row["sender_domain"]
        url_domains_list = url_domains(row["email_body"])
        if sender_domain and url_domains_list:
            mismatched = any(domain != sender_domain for domain in url_domains_list)
            df.at[idx, "link_domain_mismatch"] = int(mismatched)

    vectorizer = CountVectorizer(max_features=200, stop_words="english")
    body_vectors = vectorizer.fit_transform(df["email_body"])
    body_df = pd.DataFrame(body_vectors.toarray(), columns=[f"body_word_{i}" for i in range(body_vectors.shape[1])])
    body_df.index = df.index

    features = pd.concat([
        df[[
            "body_length",
            "subject_length",
            "url_count",
            "https_url_count",
            "email_address_count",
            "suspicious_token_count",
            "urgent_token_count",
            "attachment_token_count",
            "contains_html",
            "sender_domain_length",
            "sender_domain_is_free",
            "subject_urgent",
            "link_domain_mismatch",
        ]],
        body_df,
    ], axis=1)
    return features


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, max_features: int = 200, stop_words: Optional[str] = "english"):
        self.max_features = max_features
        self.stop_words = stop_words

    def fit(self, X: Any, y: Any = None) -> "EmailFeatureExtractor":
        df = _prepare_dataframe(X)
        self.vectorizer_ = CountVectorizer(max_features=self.max_features, stop_words=self.stop_words)
        self.vectorizer_.fit(df["email_body"])
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        df = _prepare_dataframe(X)
        df["body_length"] = df["email_body"].apply(len)
        df["subject_length"] = df["subject"].apply(len)
        df["url_count"] = df["email_body"].apply(count_urls)
        df["https_url_count"] = df["email_body"].apply(count_https_urls)
        df["email_address_count"] = df["email_body"].apply(count_emails)
        df["suspicious_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, SUSPICIOUS_TOKENS))
        df["urgent_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, URGENCY_TOKENS))
        df["attachment_token_count"] = df["email_body"].apply(lambda text: count_tokens(text, ATTACHMENT_TOKENS))
        df["contains_html"] = df["email_body"].apply(has_html)
        df["sender_domain"] = df["sender"].apply(extract_sender_domain)
        df["sender_domain_length"] = df["sender_domain"].apply(len)
        df["sender_domain_is_free"] = df["sender_domain"].apply(lambda s: int(s in FREE_EMAIL_DOMAINS))
        df["subject_urgent"] = df["subject"].apply(lambda text: int(bool(re.search(r"\b(?:urgent|verify|confirm|action required|password|security)\b", text or "", re.IGNORECASE))))

        df["link_domain_mismatch"] = 0
        for idx, row in df.iterrows():
            sender_domain = row["sender_domain"]
            url_domains_list = url_domains(row["email_body"])
            if sender_domain and url_domains_list:
                mismatched = any(domain != sender_domain for domain in url_domains_list)
                df.at[idx, "link_domain_mismatch"] = int(mismatched)

        body_vectors = self.vectorizer_.transform(df["email_body"])
        body_df = pd.DataFrame(body_vectors.toarray(), columns=[f"body_word_{i}" for i in range(body_vectors.shape[1])])
        body_df.index = df.index

        features = pd.concat([
            df[[
                "body_length",
                "subject_length",
                "url_count",
                "https_url_count",
                "email_address_count",
                "suspicious_token_count",
                "urgent_token_count",
                "attachment_token_count",
                "contains_html",
                "sender_domain_length",
                "sender_domain_is_free",
                "subject_urgent",
                "link_domain_mismatch",
            ]],
            body_df,
        ], axis=1)
        return features
