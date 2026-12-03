import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--sample-size", type=int, default=100)
args = parser.parse_args()

if Path(args.output).exists():
    raise FileExistsError("Evaluation file already exists.")

df = pd.read_csv(args.input)

df = df.sample(
    n=min(args.sample_size, len(df)),
    random_state=42
).copy()

df["human_sentiment"] = ""

columns = [
    "comment_id",
    "comment_text",
    "predicted_sentiment",
    "predicted_confidence",
    "human_sentiment"
]

df[columns].to_csv(args.output, index=False, encoding="utf-8")

print(f"Saved {len(df)} comments to {args.output}")