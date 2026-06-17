from pathlib import Path
from math import ceil

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .features import EmailFeatureExtractor


def create_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("features", EmailFeatureExtractor()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=random_state)),
    ])


def _safe_train_test_split(X, y, test_size, random_state):
    class_counts = y.value_counts()
    n_samples = len(y)
    n_classes = len(class_counts)

    if isinstance(test_size, float):
        min_test_samples = max(n_classes, ceil(test_size * n_samples))
        if min_test_samples > test_size * n_samples:
            test_size = min(0.5, max(test_size, n_classes / n_samples))

    stratify = y if class_counts.min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, stratify=stratify, random_state=random_state)


def train_model(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = _safe_train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = create_pipeline(random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_test, y_test, y_pred


def evaluate_model(y_true, y_pred):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics


def save_model(model, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
