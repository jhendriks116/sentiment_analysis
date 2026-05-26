"""Inference core for the sentiment classifier.

This module is intentionally framework agnostic. It knows how to load a trained
pipeline and turn raw text into a prediction, and nothing else. The Streamlit app
imports it today. A FastAPI service can import the exact same class later with no
changes here. Separating inference logic from the serving layer is deliberate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib

from preprocessing import clean_text

logger = logging.getLogger(__name__)

#Default location of the persisted pipeline
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sentiment_pipeline.joblib"

@dataclass
class Prediction:
    #A single sentiment prediction with calibrated confidence
    label: str              #"positive" | "negative"
    confidence: float       #probability of the predicted label

    def as_dict(self) -> dict:
        return {"label": self.label, "confidence": round(self.confidence, 4)}
    
class SentimentModel:
    #Loads a trained sci-kit learn pipeline and serves predictions on raw text
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self._pipeline = None

    def load(self) -> "SentimentModel":
        #Load the persisted pipeline from disk
        if self._pipeline is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"No trained model at {self.model_path}. Run 'python src/train.py' first.")
            logger.info("Loading model from %s", self.model_path)
            self._pipeline = joblib.load(self.model_path)
        return self
    
    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None
    
    def predict(self, text: str) -> Prediction:
        #Predict sentiment for a single raw review string
        if self._pipeline is None:
            self.load()
        if not text or not text.strip():
            raise ValueError("Input text is empty")
        
        cleaned = clean_text(text)
        proba = self._pipeline.predict_proba([cleaned])[0]
        classes = self._pipeline.classes_
        best_idx = proba.argmax()
        return Prediction(label = str(classes[best_idx]), confidence = float(proba[best_idx]))
    
    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        #Predict sentiment for many reviews at once
        if self._pipeline is None:
            self.load()
        cleaned = []
        for text in texts:
            cleaned.append(clean_text(text))
        probas = self._pipeline.predict_proba(cleaned)
        classes = self._pipeline.classes_
        out = []
        for prob in probas:
            idx = prob.argmax()
            out.append(Prediction(label = str(classes[idx]), confidence = float(prob[idx])))
        return out