"""Apply a trained model to collected comments; outputs predictions, not ground truth."""
import argparse
from pathlib import Path
import joblib
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/eddsworld_comments.csv")
parser.add_argument("--model", default="models/sentiment_model.joblib")
parser.add_argument("--output", default="data/eddsworld_predictions.csv")
args = parser.parse_args()
if not Path(args.model).exists():
    raise SystemExit("Model missing: train first (README).")
if not Path(args.input).exists():
    raise SystemExit("Comments CSV missing: collect first (README).")
df = pd.read_csv(args.input)
if "comment_text" not in df.columns:
    raise SystemExit("CSV requires comment_text column")
model = joblib.load(args.model)  # Load only models you created/trust.
texts = df["comment_text"].fillna("").astype(str)
df["predicted_sentiment"] = model.predict(texts)
prob = model.predict_proba(texts)
df["predicted_confidence"] = prob.max(axis=1).round(3)
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False, encoding="utf-8-sig")
print("Predicted sentiment counts (NOT verified true sentiment):")
print(df["predicted_sentiment"].value_counts().to_string())
print(f"Saved {out}")
