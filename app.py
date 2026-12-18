
import re
import json
from pathlib import Path

import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "phishing_model.joblib"
VECTORIZER_PATH = BASE_DIR / "model" / "tfidf_vectorizer.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

st.set_page_config(
    page_title="Phishing Email Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Phishing Email Detection System")
st.write(
    "A machine learning application that analyzes email text "
    "and predicts whether it is phishing or safe."
)

st.divider()

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


model, vectorizer = load_model()

if model is None or vectorizer is None:
    st.error("Trained model or vectorizer not found.")
    st.info("Run python train_model.py first.")
    st.stop()

st.subheader("📧 Email Analysis")

email_text = st.text_area(
    "Paste your email content here:",
    height=200,
    placeholder="Enter the email subject and message..."
)

if st.button("🔍 Detect Phishing", type="primary"):
    if not email_text.strip():
        st.warning("Please enter an email before clicking Predict.")

    else:
        features = vectorizer.transform([email_text])
        prediction = model.predict(features)[0]
        is_phishing = prediction in (1, "1", "Phishing", "Phishing Email")

        confidence_text = ""
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            classes = list(model.classes_)
            target_cls = 1 if is_phishing and 1 in classes else (0 if not is_phishing and 0 in classes else prediction)
            if target_cls in classes:
                confidence = float(probs[classes.index(target_cls)])
                confidence_text = f" (Confidence: {confidence * 100:.2f}%)"

        url_count = len(
            re.findall(r"https?://|www\.", email_text, re.I)
        )

        suspicious_words = [
            "verify", "urgent", "password", "account",
            "suspended", "click here", "login",
            "confirm", "bank", "winner", "prize",
            "limited time", "update your account"
        ]

        found_words = [
            word for word in suspicious_words
            if word in email_text.lower()
        ]

        st.divider()
        st.subheader("Prediction Result")

        if is_phishing:
            st.error(f"⚠️ PHISHING EMAIL DETECTED{confidence_text}")
            st.write(
                "The model classified this email as phishing. "
                "Do not trust links or requests for sensitive information "
                "without independent verification."
            )
        else:
            st.success(f"✅ EMAIL CLASSIFIED AS SAFE{confidence_text}")
            st.write(
                "The model classified this email as safe. "
                "This does not guarantee that the email is genuine."
            )

        st.subheader("Email Feature Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("URLs detected", url_count)

        with col2:
            st.metric(
                "Suspicious keywords found",
                len(found_words)
            )

        if found_words:
            st.write("Detected keywords:", ", ".join(found_words))
        else:
            st.write("No listed suspicious keywords were detected.")

st.divider()

st.subheader("📊 Model Evaluation")

if METRICS_PATH.exists():
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )
    col2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )
    col3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )
    col4.metric(
        "F1 Score",
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    st.write("### Confusion Matrix")

    labels = metrics.get("labels", ["Legitimate", "Phishing"])
    cm = pd.DataFrame(
        metrics["confusion_matrix"],
        index=labels,
        columns=labels
    )

    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(cm.columns)))
    ax.set_yticks(range(len(cm.index)))
    ax.set_xticklabels(cm.columns)
    ax.set_yticklabels(cm.index)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Confusion Matrix")

    for i in range(len(cm.index)):
        for j in range(len(cm.columns)):
            ax.text(
                j, i, str(cm.iloc[i, j]),
                ha="center", va="center"
            )

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("Evaluation metrics will appear after model training.")

st.divider()

st.caption(
    "Phishing Email Detection System | "
    "Python | Scikit-learn | Streamlit"
)
