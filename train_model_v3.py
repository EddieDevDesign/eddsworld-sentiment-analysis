"""Train a first sentiment classifier on an EXISTING labeled CSV downloaded from Hugging Face.

Columns expected: CommentText, Sentiment. Train/test split is by unique normalized text
so repeated comments cannot appear in both sets. Dataset may contain synthetic/AI labels.
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline, FeatureUnion

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Local labeled CSV: youtube-comments-sentiment.csv")
parser.add_argument("--sample-size", type=int, default=15000)
parser.add_argument("--model", default="models/sentiment_model.joblib")
args = parser.parse_args()
if args.sample_size < 30:
    parser.error("--sample-size must be at least 30")
if not Path(args.input).exists():
    raise SystemExit("Training CSV not found. See README for dataset link.")
# Read only necessary columns, keeping memory usage manageable.
df = pd.read_csv(args.input, usecols=["CommentText", "Sentiment"])
df = df.dropna(subset=["CommentText", "Sentiment"]).copy()
df["CommentText"] = df["CommentText"].astype(str).str.strip()
df["Sentiment"] = df["Sentiment"].astype(str).str.strip().str.lower()
df = df[(df["CommentText"] != "") & df["Sentiment"].isin(["positive", "negative", "neutral"])]
# Normalize repeated text to limit direct train/test contamination.
df["normalized"] = df["CommentText"].str.lower().str.replace(r"\s+", " ", regex=True)
conflicts = df.groupby("normalized")["Sentiment"].nunique()
df = df[~df["normalized"].isin(conflicts[conflicts > 1].index)]
df = df.drop_duplicates("normalized")
if len(df) < 100:
    raise SystemExit("Insufficient usable labeled examples")
# Approximate stratified sampling so minority classes are represented.
n = min(args.sample_size, len(df))
if n < len(df):
    _, df = train_test_split(df, test_size=n, stratify=df["Sentiment"], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    df["CommentText"], df["Sentiment"], test_size=0.2, stratify=df["Sentiment"], random_state=42)

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000
        )),
        ("character", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        ))
    ])),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"Evaluated on {len(X_test)} held-out general YouTube comments")
print(classification_report(y_test, pred, digits=3, zero_division=0))
print("Confusion matrix (rows=true, cols=predicted; order negative, neutral, positive):")
labels = ["negative", "neutral", "positive"]
print(confusion_matrix(y_test, pred, labels=labels))
out = Path(args.model)
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out)
print(f"Saved model to {out}")
print("IMPORTANT: This is not an Eddsworld-specific accuracy estimate. Evaluate on manually labeled fandom comments next.")
