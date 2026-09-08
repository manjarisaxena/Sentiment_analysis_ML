# 📊 ReviewPulse — AI Sentiment Analysis Web App

A full-stack sentiment analysis platform that classifies customer reviews as **Positive**, **Negative**, or **Neutral** in real time, with a CSV batch-analysis dashboard, REST API, and per-user history — built on a from-scratch ML pipeline (no third-party AI APIs).

### 🌐 Live Demo

**[ReviewPulse — Live Application](https://sentiment-analysis-ml-1tww.onrender.com/)**

## ✨ Features

* **Live sentiment analyzer** — paste any text, get instant classification with a confidence-scored polarity meter
* **CSV batch dashboard** — upload a dataset of reviews, get KPI cards, a sentiment-distribution donut chart, average-rating-by-sentiment bar chart, and a searchable/filterable results table
* **Keyword extraction** — top words associated with each sentiment class, per batch
* **REST API** — `/api/analyze` and `/api/batch` endpoints for programmatic access
* **Auth & history** — register/login (hashed passwords), every analysis and batch is saved to your account
* **Sample dataset** — one-click demo using real Amazon product reviews

## 🧠 Model

* **Preprocessing:** lowercase, strip URLs/HTML/punctuation, collapse whitespace
* **Vectorization:** TF-IDF, unigrams + bigrams, English stop words removed
* **Classifier:** `LinearSVC` with `class_weight="balanced"`, wrapped in `CalibratedClassifierCV` for probability scores
* **Classes:** `0 = Negative`, `1 = Positive`, `2 = Neutral`

Retrain with your own data:

```bash
python build_dataset.py   # builds training_data.csv
python train_model.py     # trains + saves model/model
```

## 🛠 Tech Stack

Flask · Flask-SQLAlchemy · SQLite · scikit-learn · pandas · Chart.js · Vanilla JS

## 🚀 Run locally

```bash
pip install -r requirements.txt
python app.py
# visit http://localhost:5000
```

## ☁️ Deployment

The application is deployed and publicly accessible on **Render**.

**Live URL:** https://sentiment-analysis-ml-1tww.onrender.com/

The repository includes a `Procfile` and `runtime.txt` and is ready for deployment:

```text
web: gunicorn app:app
```

Set a `SECRET_KEY` environment variable in production.

## 📡 REST API

```bash
curl -X POST https://sentiment-analysis-ml-1tww.onrender.com/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!"}'
```

See `/about` in the running app for full API documentation.

## 📂 Project Structure

```text
app.py                    # Flask app: routes, auth, API, batch processing
build_dataset.py          # Builds the balanced training dataset
train_model.py            # Trains and saves the TF-IDF + SVM model
model/                    # Saved model, vectorizer, metrics.json
templates/                # Jinja2 templates
static/css, static/js      # Design system + frontend logic
sample_reviews.csv        # Demo dataset for the dashboard
```
