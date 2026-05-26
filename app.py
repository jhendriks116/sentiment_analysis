"""Streamlit UI for the sentiment classifier.

This is a thin client. By default, it calls teh FastAPI backend over HTTP. If
the API is unreachable, it falls back to loading the model in process so the
demo still works as a single deployable app.
"""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from inference import SentimentModel

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title = "Movie Review Sentiment", layout = "centered")

@st.cache_resource
def get_local_model() -> SentimentModel:
    #Fallback model, loaded in process only if the API is unreachable
    return SentimentModel().load()

def api_available() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout = 2)
        return r.ok and r.json().get("model_loaded", False)
    except requests.RequestException:
        return False
    
def classify(text: str) -> tuple[str, float, str]:
    #Return (label, confidence, source). Tries the API, falls back local
    try:
        r = requests.post(f"{API_URL}/predict", json = {"text": text}, timeout = 5)
        r.raise_for_status()
        data = r.json()
        return data["label"], data["confidence"], "FastAPI backend"
    except requests.RequestException:
        pred = get_local_model().predict(text)
        return pred.label, pred.confidence, "local fallback"
    
st.title("Movie Review Sentiment Analysis")
st.caption("Type a movie review. The model predicts positive or negative. The UI calls a FastAPI backend, with a built-in local fallback.")

#Show which backend is serving
if api_available():
    st.info(f"Connected to FastAPI backend at {API_URL}")
else:
    st.warning("API not reachable. Using in-process model fallback.")

EXAMPLES = {
    "— pick an example —": "",
    "Clearly positive": "An absolute masterpiece. The performances were gripping and the script was superb from start to finish.",
    "Clearly negative": "A tedious, forgettable mess. The plot dragged and the acting was wooden throughout.",
    "Tricky negation": "I expected to hate this, but it was not boring at all — actually quite compelling."
}

choice = st.selectbox("Try an example, or write your own below:", list(EXAMPLES.keys()))
review = st.text_area("Your review", value = EXAMPLES[choice], height = 160, placeholder = "Type a movie review here...")

if st.button("Analyse sentiment", type = "primary"):
    if not review.strip():
        st.warning("Please enter some text first")
    else:
        try:
            label, confindence, source = classify(review)
            if label == "positive":
                st.success(f"**Positive** - confidence: {confindence:.0%}")
            else:
                st.error(f"**Negative** - confidence: {confindence:.0%}")
            st.progress(confindence)
            st.caption(f"Served by: {source}")
        except FileNotFoundError:
            st.error("No model found. Run 'python src/train.py' first.")

st.divider()
st.caption("TF-IDF (unigram+bigram) + Logistic Regression | Negation-aware preprocessing | Streamlit UI -> FastAPI backend | Built by Jordan Hendriks")