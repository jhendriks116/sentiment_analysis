"""Train and persist the sentiment classifier.

Uses IMDb's CANONICAL 25k train / 25k test split, so results are comparable
to published baselines. It also wraps the TF-iDF vectoriser and Logistic 
Regression in a single sci-kit learn Pipeline. This guarantees the vectoriser
is fit only on training filds and makes the saved artifact a single, self-contained
object. Real numbers (accuracy, precision/recall/F1) are reported to stdout and
writes a metrics.json the README can quote.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from data_loader import load_imdb_split
from preprocessing import clean_text

logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_pipeline-joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

def build_pipeline() -> Pipeline:
    #TF-IDF - logistic Regression
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features = 20000, ngram_range = (1, 2), sublinear_tf = True)),
        ("clf", LogisticRegression(max_iter = 1000, C = 1.0))
    ])

def main() -> None:
    logger.info("Loading IMDb canonical split...")
    train_texts, train_labels = load_imdb_split("train")
    test_texts, test_labels = load_imdb_split("test")
    logger.info("Train = %d     Test = %d", len(train_texts), len(test_texts))

    logger.info("Cleaning text (negation-preserving)...")
    train_clean = []
    test_clean = []
    for text in train_texts:
        train_clean.append(clean_text(text))
    for text in test_texts:
        test_clean.append(clean_text(text))

    logger.info("Training pipeline...")
    pipe = build_pipeline()
    pipe.fit(train_clean, train_labels)

    logger.info("Evaluatin on held-out test set...")
    preds = pipe.predict(test_clean)
    acc = accuracy_score(test_labels, preds)
    report = classification_report(test_labels, preds, output_dict = True)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(test_labels, preds))

    MODEL_PATH.parent.mkdir(parents = True, exist_ok = True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"accuracy": acc, "report": report}, indent = 2))
    logger.info("Saved model -> %s", MODEL_PATH)
    logger.info("Saved metrics -> %s", METRICS_PATH)

if __name__ == "__main__":
    main()