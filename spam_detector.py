"""
spam_detector.py
-----------------
Complete AI/ML pipeline for SMS/Email spam detection.

Pipeline stages:
1. Load data
2. Text preprocessing (cleaning, normalization)
3. Feature extraction (TF-IDF vectorization)
4. Train/test split
5. Train multiple ML models (Naive Bayes, Logistic Regression, Linear SVM)
6. Evaluate & compare models (accuracy, precision, recall, F1, confusion matrix)
7. Save the best model + vectorizer for reuse
8. Provide a predict() function to classify new messages

Run:
    python spam_detector.py
"""

import re
import string
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data/spam_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models/spam_model.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models/tfidf_vectorizer.joblib")
REPORT_PATH = os.path.join(BASE_DIR, "outputs/evaluation_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "outputs/confusion_matrix.png")
COMPARISON_PATH = os.path.join(BASE_DIR, "outputs/model_comparison.png")


# -------------------------------------------------------------------
# 1. TEXT PREPROCESSING
# -------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Normalizes raw message text before feature extraction:
    - lowercase
    - remove URLs
    - remove punctuation & digits
    - collapse extra whitespace
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)          # replace links with token
    text = re.sub(r"\d+", " NUM ", text)                      # replace numbers with token
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------------------------------------------------
# 2. LOAD & PREPARE DATA
# -------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["label", "message"])
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    df["clean_message"] = df["message"].apply(clean_text)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    return df


# -------------------------------------------------------------------
# 3. TRAIN & EVALUATE MULTIPLE MODELS
# -------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["target"],
        test_size=0.2, random_state=42, stratify=df["target"]
    )

    # TF-IDF: turns text into weighted numeric feature vectors
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)

        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
        }
        trained_models[name] = model

    # Pick best model by F1 score (good balance for imbalanced spam/ham data)
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = trained_models[best_name]
    best_preds = best_model.predict(X_test_vec)

    # ---- Save evaluation report ----
    with open(REPORT_PATH, "w") as f:
        f.write("SPAM DETECTION - MODEL EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        for name, metrics in results.items():
            f.write(f"{name}\n")
            for k, v in metrics.items():
                f.write(f"  {k:10s}: {v:.4f}\n")
            f.write("\n")
        f.write(f"BEST MODEL (by F1 score): {best_name}\n\n")
        f.write("Detailed classification report for best model:\n")
        f.write(classification_report(y_test, best_preds, target_names=["ham", "spam"]))
    print(f"Evaluation report saved to {REPORT_PATH}")

    # ---- Confusion matrix plot for best model ----
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")

    # ---- Model comparison bar chart ----
    metrics_df = pd.DataFrame(results).T
    metrics_df.plot(kind="bar", figsize=(8, 5))
    plt.title("Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=150)
    plt.close()
    print(f"Model comparison chart saved to {COMPARISON_PATH}")

    # ---- Print summary to console ----
    print("\nModel performance summary:")
    print(metrics_df.round(4))
    print(f"\nBest model selected: {best_name}")

    # ---- Save best model + vectorizer ----
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nSaved best model to {MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")

    return best_model, vectorizer, results


# -------------------------------------------------------------------
# 4. PREDICTION ON NEW MESSAGES
# -------------------------------------------------------------------
def predict_message(message: str, model=None, vectorizer=None):
    """Load model/vectorizer from disk if not passed in, and classify a new message."""
    if model is None:
        model = joblib.load(MODEL_PATH)
    if vectorizer is None:
        vectorizer = joblib.load(VECTORIZER_PATH)

    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]

    label = "SPAM" if pred == 1 else "HAM (not spam)"

    # Confidence score if model supports probability/decision function
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = max(model.predict_proba(vec)[0])
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        confidence = 1 / (1 + pow(2.71828, -score))  # sigmoid approx for SVM margin

    return label, confidence


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading and preprocessing data...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} messages ({(df['target']==1).sum()} spam, {(df['target']==0).sum()} ham)\n")

    print("Training models...")
    best_model, vectorizer, results = train_and_evaluate(df)

    print("\n" + "=" * 50)
    print("Testing on new sample messages:")
    print("=" * 50)
    test_messages = [
        "Congratulations! You've won a free iPhone, click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: verify your bank account immediately or it will be suspended",
        "Can you send me the homework notes from today's class?",
    ]
    for msg in test_messages:
        label, conf = predict_message(msg, best_model, vectorizer)
        conf_str = f"{conf:.2%}" if conf is not None else "n/a"
        print(f"\nMessage: {msg}\n -> Prediction: {label}  (confidence: {conf_str})")
