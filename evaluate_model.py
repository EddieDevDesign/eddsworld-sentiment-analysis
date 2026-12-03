"""Evaluate sentiment predictions against manually annotated comments.

Usage:
  python evaluate_model.py --input "data/wtfuture_evaluation.csv"

The 'unclear' category is counted, but excluded from 3-class metrics because
this model cannot predict it. The original annotated CSV is never modified.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

LABELS = ["negative", "neutral", "positive"]
VALID_HUMAN_LABELS = set(LABELS) | {"unclear"}


def read_csv_with_fallback(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the CSV as UTF-8 or Windows-1252.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate predicted sentiment against human labels")
    parser.add_argument("--input", required=True, help="Path to annotated evaluation CSV")
    parser.add_argument("--output-dir", default="results", help="Folder for evaluation results")
    args = parser.parse_args()

    df = read_csv_with_fallback(args.input)
    required = {"comment_id", "comment_text", "human_sentiment", "predicted_sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    for col in ("human_sentiment", "predicted_sentiment"):
        df[col] = df[col].str.strip().str.lower()

    if df["comment_id"].duplicated().any():
        print("WARNING: Duplicate comment IDs found. Check the evaluation CSV.")

    invalid = df.loc[(df["human_sentiment"] != "") & ~df["human_sentiment"].isin(VALID_HUMAN_LABELS)]
    if not invalid.empty:
        raise ValueError(f"Invalid human labels at CSV data rows: {(invalid.index + 2).tolist()}")

    blank = int(df["human_sentiment"].eq("").sum())
    unclear = int(df["human_sentiment"].eq("unclear").sum())
    evaluable = df[df["human_sentiment"].isin(LABELS)].copy()
    bad_preds = evaluable.loc[~evaluable["predicted_sentiment"].isin(LABELS)]
    if not bad_preds.empty:
        raise ValueError(f"Invalid model predictions at CSV data rows: {(bad_preds.index + 2).tolist()}")

    print(f"Total comments: {len(df)}")
    print(f"Unlabeled: {blank}")
    print(f"Unclear (excluded from 3-class metrics): {unclear}")
    print(f"Evaluable comments: {len(evaluable)}")
    print("\nHuman label counts (including unclear):")
    print(df["human_sentiment"].value_counts().to_string())

    if evaluable.empty:
        print("\nNo evaluable comments yet. Fill human_sentiment with negative, neutral, or positive.")
        return

    y_true = evaluable["human_sentiment"]
    y_pred = evaluable["predicted_sentiment"]
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy on evaluable comments: {accuracy:.3f} ({int((y_true == y_pred).sum())}/{len(evaluable)})")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=3))
    print("Confusion matrix (rows=human, columns=model; negative, neutral, positive):")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(cm)

    missing_classes = [label for label in LABELS if label not in set(y_true)]
    if missing_classes:
        print("\nCAUTION: No human examples of: " + ", ".join(missing_classes))
        print("Their recall/F1 cannot be meaningfully assessed on this sample.")

    majority_accuracy = y_true.value_counts().max() / len(y_true)
    print(f"Majority-class baseline accuracy on this sample: {majority_accuracy:.3f}")
    print("CAUTION: This is agreement with one annotator on a small sample, not general fandom accuracy.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluable["correct"] = y_true.eq(y_pred)
    evaluable.loc[~evaluable["correct"]].to_csv(out / "misclassified_comments.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / "confusion_matrix.csv")
    summary = {
        "total": len(df), "unlabeled": blank, "unclear": unclear,
        "evaluable": len(evaluable), "correct": int(evaluable["correct"].sum()),
        "accuracy": accuracy, "majority_class_baseline_accuracy": majority_accuracy,
        "human_label_counts": {label: int((df["human_sentiment"] == label).sum()) for label in [*LABELS, "unclear"]},
        "classification_report": classification_report(y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True),
        "label_order": LABELS,
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved results in: {out.resolve()}")
    print("- misclassified_comments.csv\n- confusion_matrix.csv\n- evaluation_summary.json")


if __name__ == "__main__":
    main()
