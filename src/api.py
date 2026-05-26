"""FastAPI service for the sentiment classifier.

This is the serving layer. It owns no ML logic, and imports the same framework 
agnotstic SentimentModel that the Streamlit app uses, validates requests/responses
with pydantic, and exposes them over HTTP. The model is loaded once at startup.
"""

from __future__ import annotations

import os
import sys
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference import SentimentModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

#Single shared model instance
_model = SentimentModel()

@asynccontextmanager
async def lifespan(app: FastAPI):
    #Load the model once when the service boots
    try:
        _model.load()
        logger.info("Model loaded and ready")
    except FileNotFoundError:
        #Don't crash service. Will return 503 until model exists
        logger.warning("No model found at startup. Train one with src.train.py")
    yield

app = FastAPI(
    title = "Sentiment Analysis API",
    description = "Classifies movie reviews as positive or negative.",
    version = "1.0.0",
    lifespan = lifespan
)

#Request / Response Schemas
class ReviewRequest(BaseModel):
    text: str = Field(..., min_length = 1, description = "Raw review text to classify.", json_schema_extra = {"example": "An absolute masterpiece from start to finish"})

class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length = 1, description = "A list of review texts.")

class PredictionResponse(BaseModel):
    label: str = Field(..., description = "'positive' or 'negative'.")
    confidence: float = Field(..., ge = 0.0, le = 1.0, description = "Probability of the predicted label.")

class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

#Endpoints
@app.get("/health", response_model = HealthResponse, tags = ["meta"])
def health() -> HealthResponse:
    #Liveness / readiness check. Used by UI and by orchestrators
    return HealthResponse(status = "ok", model_loaded = _model.is_loaded)

@app.post("/predict", response_model = PredictionResponse, tags = ["inference"])
def predict(req: ReviewRequest) -> PredictionResponse:
    #Classify a single review
    if not _model.is_loaded:
        raise HTTPException(status_code = 503, detail = "Model not loaded. Please train a model first.")
    try:
        pred = _model.predict(req.text)
    except ValueError as e:
        raise HTTPException(status_code = 422, detail = str(e))
    return PredictionResponse(**pred.as_dict())

@app.post("/predict/batch", response_model = BatchResponse, tags = ["inference"])
def predict_batch(req: BatchRequest) -> BatchResponse:
    #Classify many reviews in one call
    if not _model.is_loaded:
        raise HTTPException(status_code = 503, detail = "Model not loaded. Please train a model first.")
    preds = _model.predict_batch(req.texts)
    return BatchResponse(predictions = [PredictionResponse(**p.as_dict()) for p in preds])