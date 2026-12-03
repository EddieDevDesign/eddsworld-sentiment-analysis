import pandas as pd
from pathlib import Path

df = pd.read_csv("data/wtfuture_predictions.csv")

sample = df.sample(n=100, random_state=42)

sample["human_sentiment"] = ""

sample = sample[
    [
        "comment_id",
        "comment_text",
        "predicted_sentiment",
        "predicted_confidence",
        "human_sentiment",
    ]
]

Path("data").mkdir(exist_ok=True)

sample.to_csv("data/wtfuture_evaluation.csv", index=False, encoding="utf-8-sig")

print(f"Created evaluation dataset with {len(sample)} comments.")