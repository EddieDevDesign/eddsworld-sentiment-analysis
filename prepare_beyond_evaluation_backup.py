
import pandas as pd
from pathlib import Path

# Load The Beaster Bunny predictions from V3
df = pd.read_csv(
    "data/the_beaster_bunny_predictions_v3.csv",
    encoding="utf-8-sig"
)

# Select 100 random comments reproducibly
sample = df.sample(n=100, random_state=42).copy()

# Add an empty column for manual annotations
sample["human_sentiment"] = ""

# Keep the necessary columns
sample = sample[
    [
        "comment_id",
        "comment_text",
        "predicted_sentiment",
        "predicted_confidence",
        "human_sentiment"
    ]
]

# Ensure the data folder exists
Path("data").mkdir(exist_ok=True)

# Save the evaluation file in UTF-8 format
sample.to_csv(
    "data/the_beaster_bunny_evaluation.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"Created Beyond evaluation dataset with {len(sample)} comments.")
