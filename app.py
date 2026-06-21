"""
ReviewPulse — AI-powered sentiment analysis web app.

Features:
  - User auth (register/login/logout) with hashed passwords, SQLite via SQLAlchemy
  - Live single-review sentiment analyzer (TF-IDF + Calibrated LinearSVC)
  - Public REST API (/api/analyze, /api/batch) for programmatic access
  - CSV bulk upload -> batch sentiment dashboard with charts
  - Per-user analysis history, saved to DB
  - Top-keyword extraction per sentiment class (powers the "word cloud" view)
"""
import os
import re
import io
import json
import joblib
from datetime import datetime
from collections import Counter

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'reviewpulse.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB CSV cap

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)

db = SQLAlchemy(app)

LABEL_NAMES = {0: "Negative", 1: "Positive", 2: "Neutral"}
LABEL_EMOJI = {"Negative": "😟", "Positive": "😀", "Neutral": "😐"}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "is", "it", "this", "that", "of", "to", "and", "in", "for",
    "on", "with", "was", "were", "are", "i", "you", "my", "me", "very", "but",
    "be", "as", "at", "so", "not", "all", "had", "has", "have", "from", "or",
    "its", "im", "after", "just", "out", "if", "we", "they", "their", "your",
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    analyses = db.relationship("Analysis", backref="user", lazy=True, cascade="all, delete-orphan")
    batches = db.relationship("Batch", backref="user", lazy=True, cascade="all, delete-orphan")


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    text = db.Column(db.Text, nullable=False)
    label = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    neg_score = db.Column(db.Float)
    pos_score = db.Column(db.Float)
    neu_score = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Batch(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    filename = db.Column(db.String(255), nullable=False)
    total_rows = db.Column(db.Integer, nullable=False)
    positive_pct = db.Column(db.Float)
    negative_pct = db.Column(db.Float)
    neutral_pct = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Sentiment engine
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"http\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s']")
MULTI_SPACE_RE = re.compile(r"\s+")

_model = None
_vectorizer = None
_metrics = {}


def load_model():
    global _model, _vectorizer, _metrics
    model_dir = os.path.join(BASE_DIR, "model")
    _model = joblib.load(os.path.join(model_dir, "sentiment_model.joblib"))
    _vectorizer = joblib.load(os.path.join(model_dir, "sentiment_vectorizer.joblib"))
    metrics_path = os.path.join(model_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            _metrics = json.load(f)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def analyze_text(raw_text: str) -> dict:
    """Run a single piece of text through the model and return a rich result dict."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        return {
            "label": "Neutral", "emoji": "😐", "confidence": 0.34,
            "scores": {"Negative": 0.33, "Positive": 0.33, "Neutral": 0.34},
            "polarity": 50,
        }
    vec = _vectorizer.transform([cleaned])
    pred = int(_model.predict(vec)[0])
    proba = _model.predict_proba(vec)[0]

    scores = {LABEL_NAMES[i]: round(float(proba[i]), 4) for i in range(len(proba))}
    label = LABEL_NAMES[pred]
    confidence = scores[label]

    # polarity: 0 = fully negative, 100 = fully positive, scaled for the UI meter
    polarity = round((scores["Positive"] + 0.5 * scores["Neutral"]) * 100, 1)

    return {
        "label": label,
        "emoji": LABEL_EMOJI[label],
        "confidence": confidence,
        "scores": scores,
        "polarity": polarity,
    }


def extract_keywords(texts, label_filter, predictions, top_n=12):
    """Top frequent meaningful words for a given sentiment label, across a batch."""
    words = Counter()
    for text, pred_label in zip(texts, predictions):
        if pred_label != label_filter:
            continue
        for w in clean_text(text).split():
            if len(w) > 2 and w not in ENGLISH_STOPWORDS:
                words[w] += 1
    return [{"word": w, "count": c} for w, c in words.most_common(top_n)]


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    return User.query.get(uid)


def login_required_redirect():
    if not session.get("user_id"):
        flash("Please log in to continue.", "error")
        return redirect(url_for("login"))
    return None


# ---------------------------------------------------------------------------
# Routes — pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", user=current_user())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("cpassword", "")

        if not name or not email or not password:
            flash("Please fill out all fields.", "error")
        elif not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            flash("Please enter a valid email address.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "error")
        else:
            user = User(name=name, email=email, password=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("register.html", user=current_user())


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            session["name"] = user.name
            flash(f"Welcome back, {user.name}!", "success")
            return redirect(url_for("dashboard"))
        flash("Incorrect email or password.", "error")

    return render_template("login.html", user=current_user())


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


@app.route("/dashboard", methods=["GET"])
def dashboard():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp
    return render_template("dashboard.html", user=current_user())


@app.route("/history")
def history():
    redirect_resp = login_required_redirect()
    if redirect_resp:
        return redirect_resp
    user = current_user()
    analyses = Analysis.query.filter_by(user_id=user.id).order_by(Analysis.created_at.desc()).limit(100).all()
    batches = Batch.query.filter_by(user_id=user.id).order_by(Batch.created_at.desc()).limit(50).all()
    return render_template("history.html", user=user, analyses=analyses, batches=batches)


@app.route("/about")
def about():
    return render_template("about.html", user=current_user(), metrics=_metrics)


# ---------------------------------------------------------------------------
# Routes — live single-text analysis (form-submitted from the homepage widget)
# ---------------------------------------------------------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or request.form
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 characters)"}), 400

    result = analyze_text(text)

    user = current_user()
    record = Analysis(
        user_id=user.id if user else None,
        text=text,
        label=result["label"],
        confidence=result["confidence"],
        neg_score=result["scores"]["Negative"],
        pos_score=result["scores"]["Positive"],
        neu_score=result["scores"]["Neutral"],
    )
    db.session.add(record)
    db.session.commit()

    return jsonify(result)


# ---------------------------------------------------------------------------
# Routes — public REST API
# ---------------------------------------------------------------------------
@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    POST /api/analyze
    Body: {"text": "some review text"}
    Returns: {"label": "Positive", "confidence": 0.91, "scores": {...}, "polarity": 87.4}
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "JSON body with a 'text' field is required"}), 400
    text = str(data["text"]).strip()
    if not text:
        return jsonify({"error": "'text' must not be empty"}), 400
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 characters)"}), 400

    result = analyze_text(text)
    return jsonify(result)


@app.route("/api/batch", methods=["POST"])
def api_batch():
    """
    POST /api/batch
    Body: {"texts": ["review 1", "review 2", ...]}   (max 200 per request)
    Returns: {"results": [{...}, {...}], "summary": {...}}
    """
    data = request.get_json(silent=True)
    if not data or "texts" not in data or not isinstance(data["texts"], list):
        return jsonify({"error": "JSON body with a 'texts' list is required"}), 400
    texts = [str(t).strip() for t in data["texts"] if str(t).strip()][:200]
    if not texts:
        return jsonify({"error": "No valid texts provided"}), 400

    results = [analyze_text(t) for t in texts]
    counts = Counter(r["label"] for r in results)
    total = len(results)
    summary = {label: round(100 * counts.get(label, 0) / total, 2) for label in LABEL_NAMES.values()}

    return jsonify({"results": results, "summary": summary, "total": total})


@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok", "model_loaded": _model is not None, "metrics": _metrics})


# ---------------------------------------------------------------------------
# Routes — CSV bulk upload + batch dashboard
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {"csv"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/api/upload", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Only .csv files are supported"}), 400

    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400

    text_column = request.form.get("column")
    if not text_column or text_column not in df.columns:
        # auto-detect a likely text column (works with both legacy 'object' and
        # pandas' newer dedicated string dtype)
        candidates = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
        if not candidates:
            return jsonify({"error": "No text column found", "columns": list(df.columns)}), 400
        text_column = max(candidates, key=lambda c: df[c].astype(str).str.len().mean())

    if "columns_only" in request.args:
        return jsonify({"columns": list(df.columns), "suggested": text_column})

    df = df.dropna(subset=[text_column])
    df = df.head(2000)  # safety cap for the demo deployment

    texts = df[text_column].astype(str).tolist()
    results = [analyze_text(t) for t in texts]

    df_out = df.copy()
    df_out["sentiment"] = [r["label"] for r in results]
    df_out["confidence"] = [r["confidence"] for r in results]

    counts = Counter(r["label"] for r in results)
    total = len(results)
    summary = {label: round(100 * counts.get(label, 0) / total, 2) for label in LABEL_NAMES.values()}

    rating_by_sentiment = None
    rating_col = next((c for c in df.columns if c.lower() in ("rating", "stars", "score")), None)
    if rating_col:
        try:
            df_out[rating_col] = pd.to_numeric(df_out[rating_col], errors="coerce")
            rating_by_sentiment = df_out.groupby("sentiment")[rating_col].mean().round(2).to_dict()
        except Exception:
            rating_by_sentiment = None

    keywords = {
        label: extract_keywords(texts, label, [r["label"] for r in results])
        for label in LABEL_NAMES.values()
    }

    user = current_user()
    batch = Batch(
        user_id=user.id if user else None,
        filename=secure_filename(file.filename),
        total_rows=total,
        positive_pct=summary.get("Positive", 0),
        negative_pct=summary.get("Negative", 0),
        neutral_pct=summary.get("Neutral", 0),
    )
    db.session.add(batch)
    db.session.commit()

    table_rows = df_out.head(500).fillna("").to_dict(orient="records")

    return jsonify({
        "summary": summary,
        "total": total,
        "text_column": text_column,
        "columns": list(df.columns),
        "rating_by_sentiment": rating_by_sentiment,
        "keywords": keywords,
        "rows": table_rows,
    })


@app.route("/api/sample-dataset")
def sample_dataset():
    """Lets the dashboard 'Use sample dataset' button demo the app without an upload."""
    sample_path = os.path.join(BASE_DIR, "sample_reviews.csv")
    if not os.path.exists(sample_path):
        return jsonify({"error": "Sample dataset not available"}), 404
    with open(sample_path, "rb") as f:
        from flask import send_file
        return send_file(sample_path, mimetype="text/csv", as_attachment=True, download_name="sample_reviews.csv")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
with app.app_context():
    db.create_all()
    load_model()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
