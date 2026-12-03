"""First feasibility check: inspect a CSV of collected comments."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/eddsworld_comments.csv")
args = parser.parse_args()
p = Path(args.input)
if not p.exists():
    raise SystemExit(f"Not found: {p}. Run collect_comments.py first.")
df = pd.read_csv(p)
required = {"comment_text", "comment_id"}
if not required.issubset(df.columns):
    raise SystemExit(f"Missing columns: {required - set(df.columns)}")
texts = df["comment_text"].fillna("").astype(str).str.strip()
print(f"Rows: {len(df):,}")
print(f"Nonempty comments: {(texts != '').sum():,}")
print(f"Duplicate comment IDs: {df['comment_id'].duplicated().sum():,}")
print(f"Median characters/comment: {texts.str.len().median():.0f}" if len(df) else "No comments returned")
print("\nSample comments (truncate to 160 chars):")
for i, comment in enumerate(texts.head(12), 1):
    print(f"{i:>2}. {comment[:160]}")
