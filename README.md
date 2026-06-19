# Spam Message Detection — Complete AI/ML Project

A complete, runnable project that classifies SMS/email messages as **spam** or **ham**
(legitimate) using classic Natural Language Processing (NLP) and Machine Learning.

## 1. AI/ML Concepts Used

| Concept | Where it's used |
|---|---|
| **Text Preprocessing / Cleaning** | `clean_text()` — lowercasing, URL/number normalization, punctuation removal |
| **Feature Extraction — TF-IDF** | `TfidfVectorizer` converts text into numeric vectors weighted by term importance, including unigrams + bigrams |
| **Supervised Classification** | Naive Bayes, Logistic Regression, and Linear SVM trained on labeled data |
| **Train/Test Split** | 80/20 stratified split to evaluate on unseen data |
| **Model Evaluation** | Accuracy, Precision, Recall, F1-score, Confusion Matrix |
| **Model Selection** | Best model auto-chosen by F1-score (handles class imbalance better than raw accuracy) |
| **Model Persistence** | Trained model + vectorizer saved with `joblib` for reuse without retraining |
| **Inference Pipeline** | `predict_message()` cleans, vectorizes, and classifies new/unseen text |

### Why these algorithms?
- **Naive Bayes** — the traditional baseline for spam filtering (this is the same family of
  algorithm early email spam filters like SpamAssassin used). Works very well with word-frequency
  features and is fast/lightweight.
- **Logistic Regression** — strong linear baseline, gives interpretable probability scores.
- **Linear SVM** — often the strongest performer on high-dimensional sparse text data (TF-IDF).

The project trains all three and automatically picks the best one, which is good practice
in any real ML project (compare multiple models, don't just pick one blindly).

## 2. Project Structure

```
spam_detection_project/
├── data/
│   └── spam_dataset.csv          # labeled dataset (label, message)
├── models/
│   ├── spam_model.joblib         # trained classifier (saved after running)
│   └── tfidf_vectorizer.joblib   # fitted TF-IDF vectorizer (saved after running)
├── outputs/
│   ├── evaluation_report.txt     # metrics for all models + best model details
│   ├── confusion_matrix.png      # confusion matrix of best model
│   └── model_comparison.png      # bar chart comparing all models
├── generate_dataset.py           # creates the synthetic offline dataset
├── spam_detector.py               # MAIN pipeline: preprocess, train, evaluate, save
├── predict_cli.py                 # interactive CLI to test your own messages
└── requirements.txt
```

## 3. How to Run

```bash
pip install -r requirements.txt

# Step 1 (optional — dataset already included): regenerate the dataset
python generate_dataset.py

# Step 2: train models, evaluate, and save the best one
python spam_detector.py

# Step 3: interactively test your own messages
python predict_cli.py
```

## 4. About the Dataset

This project ships with a **synthetic dataset** (`generate_dataset.py`) built from realistic
spam/ham message templates, so the whole project runs **completely offline** with no downloads.

**For a real-world version of this project**, swap in the well-known public
**SMS Spam Collection Dataset** (5,574 real labeled SMS messages, UCI Machine Learning
Repository / widely mirrored on Kaggle). It has the same two-column format
(`label,message`), so you can drop it directly into `data/spam_dataset.csv` with
zero code changes. Real-world data will show more realistic accuracy (typically
95–98%) than the synthetic data here, since the templates used for generation are
fairly distinct between classes.

## 5. Extending the Project

Ideas to take this further (good for a college/portfolio project write-up):
- **Swap in real data** (SMS Spam Collection or your own email exports) for production-grade accuracy.
- **Add more features**: message length, count of capital letters, count of special characters/digits, presence of URLs — these are strong spam signals beyond just words.
- **Try deep learning**: an LSTM or a fine-tuned transformer (e.g., DistilBERT) for higher accuracy on nuanced spam.
- **Hyperparameter tuning**: use `GridSearchCV` to tune `TfidfVectorizer` and model parameters.
- **Deploy it**: wrap `predict_message()` in a Flask/FastAPI endpoint or a simple Streamlit web app for a live demo.
- **Handle class imbalance**: if your real dataset is skewed (much more ham than spam, as in reality), try `class_weight="balanced"` in Logistic Regression/SVM.

## 6. Web App (optional)

A polished web frontend is included in `webapp/` — a dark "signal scanner" themed
UI built with Flask, calling your trained model live.

```bash
cd webapp
pip install -r ../requirements.txt flask
python app.py
```

Then open **http://localhost:5000** in your browser. Paste a message, hit
"run scan", and watch it animate through cleaning → feature extraction →
classification, then show SPAM/HAM with a confidence meter and detected
spam-signal words (free, click, urgent, etc).

```
webapp/
├── app.py              # Flask server + /api/predict endpoint
├── templates/index.html
└── static/
    ├── style.css
    └── script.js
```

This calls the exact same `predict_message()` function from `spam_detector.py`
— same model, same logic, just with a UI on top.

## 7. Sample Output

Running `spam_detector.py` prints a model comparison table, saves a confusion matrix
and bar chart to `outputs/`, and tests the trained model on a few example messages
showing predicted label + confidence score.
