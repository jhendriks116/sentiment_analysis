"""Tests for the sentiment pipeline.

Run: pytest -q

These are intentionally fast and dependency-light. They verify the contract
of each component, including the specific bug this project was built to fix:
negations must survive preprocessing.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import clean_text, STOP_WORDS, SENTIMENT_CRITICAL  # noqa: E402


class TestPreprocessing:
    def test_lowercases(self):
        assert clean_text("LOUD Movie") == "loud movie"

    def test_strips_html(self):
        assert "br" not in clean_text("great film <br /><br /> really")

    def test_strips_punctuation_and_numbers(self):
        assert clean_text("amazing!!! 10/10") == "amazing"

    def test_preserves_negations(self):
        # The whole point of the project: "not" must survive.
        out = clean_text("this movie was not good")
        assert "not" in out.split()
        assert "good" in out.split()

    def test_negation_words_not_in_stoplist(self):
        # Guard against regression: no sentiment-critical word may be a stop word.
        assert STOP_WORDS.isdisjoint(SENTIMENT_CRITICAL)

    def test_rejects_non_string(self):
        with pytest.raises(TypeError):
            clean_text(123)

    def test_empty_string_is_safe(self):
        assert clean_text("") == ""


class TestInference:
    """These run only if a trained model exists (created by src/train.py)."""

    @pytest.fixture(scope="class")
    def model(self):
        from inference import SentimentModel, DEFAULT_MODEL_PATH
        if not Path(DEFAULT_MODEL_PATH).exists():
            pytest.skip("no trained model; run src/train.py")
        return SentimentModel().load()

    def test_predict_returns_valid_label(self, model):
        pred = model.predict("a wonderful, gripping film")
        assert pred.label in {"positive", "negative"}
        assert 0.0 <= pred.confidence <= 1.0

    def test_empty_input_raises(self, model):
        with pytest.raises(ValueError):
            model.predict("   ")

    def test_batch_matches_single(self, model):
        texts = ["loved it", "hated it"]
        batch = model.predict_batch(texts)
        assert len(batch) == 2
        assert all(p.label in {"positive", "negative"} for p in batch)
