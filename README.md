# Movie Review Sentiment Analyzer Project Overview

This project is a deployed, end-to-end sentiment classification system that labels movie reviews as positive or negative. It is built to demonstrate the full ML lifecycle, being a persisted artifact, a clean inference layer, a test suite, and a live interactive demo.

The project is designed with clean, modular Python architecture and demonstrates common best practices in both fields of data science and software engineering.

---

## Results
 
Trained on the IMDb Large Movie Review Dataset (canonical 25k/25k split),
TF-IDF (unigram + bigram, 20k features) + Logistic Regression:
 
| Metric | Score |
|---|---|
| Accuracy | 0.898 |
| Precision (macro) | 0.90 |
| Recall (macro) | 0.90 |
| F1 (macro) | 0.90 |
 
Performance is balanced across both classes (~0.90 precision and recall), indicating the model is not biased towards either sentiment.
 
---

## Problem Statement

Movie reviews contain a lot of information about public opinion that can be automatically analysed and categorised based on public perception. The goal of this project is to build a model that can accurately classify the sentiment of unseen movie reviews.

---

## Dataset

IMDb Large Movie Review Dataset (v1.0)
- 50,000 labelled reviews
- Balanced dataset. I.e. 50/50 positive and negative reviews
- Split into training and testing
- Stored as individual .txt files

---

## Architecture
```
                    ┌─────────────────────┐
   browser ───────▶ │  Streamlit UI        │   (app.py, :8501)
                    │  thin HTTP client    │
                    └──────────┬───────────┘
                               │ POST /predict (HTTP/JSON)
                               ▼
                    ┌─────────────────────┐
                    │  FastAPI backend     │   (src/api.py, :8000, /docs)
                    │  validation + serving│
                    └──────────┬───────────┘
                               │ imports
                               ▼
                    ┌─────────────────────┐
                    │  SentimentModel      │   (src/inference.py)
                    │  framework-agnostic  │
                    └─────────────────────┘
```
The UI calls the API over HTTP. If the API is unreachable, it falls back to loading the model in-process, allowing the demo to continue working as a single app.

---

## Folder Structure

```
sentiment_deploy/
├── app.py                  # Streamlit UI — thin HTTP client (with local fallback)
├── src/
│   ├── data_loader.py      # Loads IMDb canonical split
│   ├── preprocessing.py    # Negation-preserving text cleaner
│   ├── train.py            # Trains Pipeline, reports metrics, persists model
│   ├── inference.py        # SentimentModel — reusable inference core
│   └── api.py              # FastAPI service (validation + serving layer)
├── tests/
│   ├── test_pipeline.py    # preprocessing + inference
│   └── test_api.py         # API endpoints + validation
├── models/                 # Trained pipeline lands here (committed for the demo)
├── Dockerfile.api          # Backend image
├── Dockerfile.ui           # Frontend image
├── docker-compose.yml      # Runs both services together
├── requirements.txt
└── .gitignore
```

---

## Dataset source:
https://ai.stanford.edu/~amaas/data/sentiment/

## Dataset Exclusion
Due to its large size, the IMDb Dataset is not included in this repository.

The following rule is defined in .gitignore:
data/aclImdb/

---

## How to Add the Dataset Locally
```bash
pip install -r requirements.txt
```

1. Download the dataset from the dataset source:
https://ai.stanford.edu/~amaas/data/sentiment/

2. Train models. This creates models/sentiment_pipeline.joblib & metrics.json.
```
python src/train.py
```

3. Run tests
```
pytest -q
```

**Two service stack (shows the full architecture):**

```bash
# Terminal 1 - start the API backend (interactive docs at http://localhost:8000/docs)
uvicorn api:app --app-dir src --port 8000
#Terminal 2 - start the UI, pointed at the backend
streamlit run app.py
```

**Or run both in containers with one command:**

```bash
docker compose up --build
# UI  - http://localhost:8501
# API - http://localhost:8000/docs
```

**To call the API directly:**

```bash
curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"text": "an absolute masterpiece"}'
# {"label":"positive","confidence":0.93}
```

---

## Technologies Used
- Python 3
- Pandas - for data handling
- Regular Expressions (re) - for text cleaning
- Scikit-learn - for machine learning
- Matplotlib & Seaborn - for data visualisation
- Streamlit app - for UI
- FastAPI - for backend

---

## Deployment

**Option A - single Streamlit Space(simple clickable link)**
The Streamlit app falls back to the in process model when no API is set, so it runs standalone.

**Option B - two services (shows the production architecture)**
Deploy FastAPI backend as a Docker service, then deploy the Streamlit UI separately and set its 'API_URL' env var to the backend's public URL.

---

## Limitations

- TF-IDF + LR has no understanding of context beyond bigrams. Sarcasm and long-range negation can still fool it. A transformer baseline is the natural next iteration.
- Trained on movie reviews. Performance will drop on other domains.

---

## Author

Jordan Hendriks