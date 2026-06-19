"""
app.py
-------
Flask web app for the spam message detector.
Loads the trained model + TF-IDF vectorizer (from ../models) and exposes:
  GET  /            -> the web UI
  POST /api/predict -> { "message": "..." } -> { label, is_spam, confidence, signals }

Run:
    python app.py
Then open http://localhost:5000
"""

import os
import sys
import re

from flask import Flask, request, jsonify, render_template

# Allow importing spam_detector.py from the parent project folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from spam_detector import predict_message, clean_text  # noqa: E402

app = Flask(__name__)

# Words/patterns that commonly drive a spam classification - shown to the user
# as "signals detected" so the UI feels explainable, not just a black box.
SIGNAL_WORDS = [
    "free", "win", "won", "winner", "urgent", "click", "claim", "prize",
    "cash", "loan", "credit", "guaranteed", "act now", "limited time",
    "congratulations", "reward", "verify", "suspended", "offer", "call now",
]


def detect_signals(message: str):
    lower = message.lower()
    found = [w for w in SIGNAL_WORDS if w in lower]
    if re.search(r"http\S+|www\S+", lower):
        found.append("link")
    if re.search(r"\$\d+|\d+%", lower):
        found.append("money amount")
    return found[:6]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Message is empty"}), 400

    label, confidence = predict_message(message)
    is_spam = label.startswith("SPAM")

    return jsonify({
        "label": "SPAM" if is_spam else "HAM",
        "is_spam": is_spam,
        "confidence": round(float(confidence) * 100, 1) if confidence is not None else None,
        "signals": detect_signals(message),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
