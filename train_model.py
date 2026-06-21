"""
Trains the ReviewPulse sentiment classifier.

Pipeline: clean text -> TF-IDF (1-2 grams, English stop words) -> LinearSVC
with class_weight='balanced' so the small negative/neutral classes aren't
drowned out by the positive majority.

Labels: 0 = Negative, 1 = Positive, 2 = Neutral
"""
import re
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

LABEL_NAMES = {0: "Negative", 1: "Positive", 2: "Neutral"}

URL_RE = re.compile(r"http\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s']")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/HTML/punctuation/digits, collapse whitespace."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def main():
    df = pd.read_csv("training_data.csv")
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    base_svc = LinearSVC(class_weight="balanced", C=1.0, max_iter=5000)
    # Calibrate so we can also expose predict_proba() for confidence %s in the UI
    model = CalibratedClassifierCV(base_svc, cv=3)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=[LABEL_NAMES[i] for i in sorted(LABEL_NAMES)], zero_division=0)

    print(f"Test accuracy: {acc:.4f}\n")
    print(report)

    # Refit on ALL data for the deployed model (more signal for a small dataset)
    X_all_vec = vectorizer.transform(df["clean_text"])
    final_model = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0, max_iter=5000), cv=3)
    final_model.fit(X_all_vec, df["label"])

    joblib.dump(final_model, "model/sentiment_model.joblib")
    joblib.dump(vectorizer, "model/sentiment_vectorizer.joblib")

    with open("model/metrics.json", "w") as f:
        json.dump({
            "test_accuracy": round(acc, 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_total": len(df),
            "label_map": LABEL_NAMES,
        }, f, indent=2)

    print("\nSaved model, vectorizer, and metrics to ./model/")


if __name__ == "__main__":
    main()
