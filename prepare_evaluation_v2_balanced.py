import pandas as pd

# Load manually labeled evaluation data
evaluation = pd.read_csv(
    "data/wtfuture_evaluation.csv",
    encoding="utf-8-sig"
)

# Load V2 predictions
predictions = pd.read_csv(
    "data/wtfuture_predictions_v2_balanced.csv",
    encoding="utf-8-sig"
)

# Keep the new predictions
predictions = predictions[
    ["comment_id", "predicted_sentiment", "predicted_confidence"]
]

# Remove old model predictions
evaluation = evaluation.drop(
    columns=["predicted_sentiment", "predicted_confidence"],
    errors="ignore"
)

# Match V2 predictions to human-labeled comments
evaluation_v2 = evaluation.merge(
    predictions,
    on="comment_id",
    how="left",
    validate="one_to_one"
)

# Verify that every evaluated comment has a prediction
if evaluation_v2["predicted_sentiment"].isna().any():
    raise ValueError("Some comments have no matching V2 prediction!")

# Save new evaluation dataset
evaluation_v2.to_csv(
    "data/wtfuture_evaluation_v2_balanced.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"Prepared {len(evaluation_v2)} comments for V2 evaluation.")