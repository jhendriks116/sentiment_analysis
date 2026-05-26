"""Tests for the FastAPI service.

Run: pytest -q

Uses FastAPI's TestClient (no live server needed). Inference-dependent tests
skip gracefully if no trained model is present, mirroring the unit tests.
"""
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient  # noqa: E402
from inference import DEFAULT_MODEL_PATH  # noqa: E402
from api import app  # noqa: E402

MODEL_EXISTS = Path(DEFAULT_MODEL_PATH).exists()
needs_model = pytest.mark.skipif(not MODEL_EXISTS, reason="no trained model; run src/train.py")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_always_responds(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert isinstance(r.json()["model_loaded"], bool)


def test_empty_text_rejected_by_validation(client):
    # min_length=1 means pydantic rejects this before the model is touched.
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422


def test_missing_field_rejected(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


@needs_model
def test_predict_returns_valid_schema(client):
    r = client.post("/predict", json={"text": "a wonderful gripping film"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"positive", "negative"}
    assert 0.0 <= body["confidence"] <= 1.0


@needs_model
def test_batch_returns_one_per_input(client):
    r = client.post("/predict/batch", json={"texts": ["loved it", "hated it", "it was fine"]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3
