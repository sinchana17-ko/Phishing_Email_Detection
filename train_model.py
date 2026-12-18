"""Train a TF-IDF + Logistic Regression phishing email classifier."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

TEXT_COL_CANDIDATES = (
    "email text",
    "text",
    "body",
    "email_text",
    "email_body",
    "message",
    "content",
    "email",
    "text_combined",
)
SUBJECT_COL_CANDIDATES = ("subject", "email subject", "email_subject", "title")
LABEL_COL_CANDIDATES = (
    "email type",
    "label",
    "class",
    "category",
    "target",
    "spam",
    "phishing",
    "is_phishing",
    "status",
)

PHISHING_VALUES = {
    "1",
    "1.0",
    "phishing",
    "phishing email",
    "spam",
    "malicious",
    "fraud",
    "true",
    "yes",
}
LEGITIMATE_VALUES = {
    "0",
    "0.0",
    "safe",
    "safe email",
    "ham",
    "legitimate",
    "legitimate email",
    "benign",
    "normal",
    "not phishing",
    "false",
    "no",
}


def find_dataset_file(dataset_arg: Optional[str] = None) -> Path:
    """Locate the CSV dataset file inside dataset/ or from an explicit path."""
    if dataset_arg:
        path = Path(dataset_arg)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {DATASET_DIR}"
        )

    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV dataset found in the 'dataset' folder.\n"
            f"Expected location: {DATASET_DIR}\n"
            "Place a real phishing email CSV dataset in 'dataset/' with a text "
            "column (e.g. 'Email Text' or 'text') and a label column "
            "(e.g. 'Email Type' or 'label')."
        )
    if len(csv_files) > 1:
        names = ", ".join(p.name for p in csv_files)
        print(f"Multiple CSV files found ({names}). Using: {csv_files[0].name}")
    return csv_files[0]


def resolve_column(
    df: pd.DataFrame, explicit: Optional[str], candidates: tuple[str, ...]
) -> Optional[str]:
    """Resolve a column name from an explicit override or common aliases."""
    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    if explicit:
        key = explicit.strip().lower()
        if key in col_lookup:
            return col_lookup[key]
        raise ValueError(
            f"Column '{explicit}' not found. Available columns: {list(df.columns)}"
        )

    for candidate in candidates:
        if candidate in col_lookup:
            return col_lookup[candidate]
    return None


def normalize_label(value: object) -> int:
    """Convert raw dataset label values to 1 (Phishing) or 0 (Legitimate)."""
    if pd.isna(value):
        raise ValueError("Encountered missing label value.")
    normalized = str(value).strip().lower()
    if normalized in PHISHING_VALUES:
        return 1
    if normalized in LEGITIMATE_VALUES:
        return 0
    raise ValueError(
        f"Unrecognized label value: {value!r}. Expected phishing/safe or 1/0."
    )


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving email tokens and URLs."""
    return re.sub(r"\s+", " ", text).strip()


def load_and_prepare_data(
    csv_path: Path,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    subject_col: Optional[str] = None,
) -> tuple[pd.Series, pd.Series]:
    """Load CSV data, validate required columns, and return clean X and y."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset file is empty: {csv_path}")

    resolved_text = resolve_column(df, text_col, TEXT_COL_CANDIDATES)
    resolved_label = resolve_column(df, label_col, LABEL_COL_CANDIDATES)
    resolved_subject = resolve_column(df, subject_col, SUBJECT_COL_CANDIDATES)

    if not resolved_text or not resolved_label:
        raise ValueError(
            "Could not automatically identify required text and label columns.\n"
            f"Found columns: {list(df.columns)}\n"
            "Pass --text-col and --label-col explicitly, or rename columns to "
            "standard names such as 'text' and 'label'."
        )

    cols_to_keep = [resolved_text, resolved_label]
    if resolved_subject and resolved_subject != resolved_text:
        cols_to_keep.append(resolved_subject)

    df = df[cols_to_keep].dropna(subset=[resolved_label]).copy()
    df[resolved_text] = df[resolved_text].fillna("").astype(str)

    if resolved_subject and resolved_subject != resolved_text:
        subjects = df[resolved_subject].fillna("").astype(str)
        combined = (subjects + " " + df[resolved_text]).map(clean_text)
    else:
        combined = df[resolved_text].map(clean_text)

    non_empty_mask = combined.str.len() > 0
    combined = combined[non_empty_mask]
    labels = df.loc[non_empty_mask, resolved_label].map(normalize_label)

    if labels.nunique() < 2:
        raise ValueError(
            "Dataset must contain both phishing (1) and legitimate (0) samples."
        )

    return combined, labels


def train_and_evaluate(
    X: pd.Series, y: pd.Series, dataset_name: str
) -> dict[str, object]:
    """Train TF-IDF + Logistic Regression and save model artifacts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n=== Evaluation Results ===")
    print(f"Dataset          : {dataset_name}")
    print(f"Train samples    : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.4f}")
    print(f"Precision        : {precision:.4f}")
    print(f"Recall           : {recall:.4f}")
    print(f"F1-Score         : {f1:.4f}")
    print("\nConfusion Matrix (rows=Actual [0=Legitimate, 1=Phishing], cols=Predicted):")
    print(cm)
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate (0)", "Phishing (1)"],
            zero_division=0,
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics = {
        "dataset_file": dataset_name,
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": {
            "legitimate_0": int((y == 0).sum()),
            "phishing_1": int((y == 1).sum()),
        },
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "labels": ["Legitimate", "Phishing"],
        "confusion_matrix": cm.tolist(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model to      : {MODEL_PATH}")
    print(f"Saved vectorizer to : {VECTORIZER_PATH}")
    print(f"Saved metrics to    : {METRICS_PATH}")
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for dataset path and column names."""
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression phishing email detector."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to CSV dataset (defaults to first CSV in dataset/).",
    )
    parser.add_argument("--text-col", type=str, default=None, help="Email text column.")
    parser.add_argument("--subject-col", type=str, default=None, help="Subject column.")
    parser.add_argument("--label-col", type=str, default=None, help="Label column.")
    return parser.parse_args()


def main() -> int:
    """Entry point for training the phishing email classifier."""
    args = parse_args()
    try:
        csv_path = find_dataset_file(args.dataset)
        print(f"Loading dataset: {csv_path}")
        X, y = load_and_prepare_data(
            csv_path,
            text_col=args.text_col,
            label_col=args.label_col,
            subject_col=args.subject_col,
        )
        train_and_evaluate(X, y, csv_path.name)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
