
import pandas as pd
from pathlib import Path

# Load Legacy comments with V3 predictions
df = pd.read_csv(
    "data/legacy_predictions_v3.csv",
    encoding="utf-8-sig"
)

# Randomly select 100 comments
sample = df.sample(n=100, random_state=42).copy()

# Create an empty column for human annotations
sample["human_sentiment"] = ""

# Keep only the required columns
sample = sample[
    [
        "comment_id",
        "comment_text",
        "predicted_sentiment",
        "predicted_confidence",
        "human_sentiment"
    ]
]

# Create the data folder if necessary
Path("data").mkdir(exist_ok=True)

# Save as UTF-8 CSV
sample.to_csv(
    "data/legacy_evaluation.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"Created Legacy evaluation dataset with {len(sample)} comments.")
