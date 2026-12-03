"""Evaluate V3 precision, recall, F1 and accuracy using the existing review CSV.

Run from the eddsworld-sentiment-starter project root:
    python evaluate_v3_metrics.py
    python evaluate_v3_metrics.py --input results/error_analysis/v3_comment_review.csv

Requires pandas and scikit-learn (already used in the ML project).
Reads the review file without modifying it. Does not train any model.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["negative", "neutral", "positive"]


def read_csv(path):
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def evaluate(subset, scope):
    truth = subset["human_sentiment"].tolist()
    preds = subset["predicted_sentiment"].tolist()
    n = len(truth)
    metrics = []
    p, r, f, support = precision_recall_fscore_support(
        truth, preds, labels=LABELS, zero_division=0
    )
    pred_counts = {label: preds.count(label) for label in LABELS}
    for i, label in enumerate(LABELS):
        s = int(support[i])
        predictions = pred_counts[label]
        metrics.append({
            "scope": scope, "class": label,
            "human_support": s, "predicted_count": predictions,
            # Precision is undefined with zero predicted items; recall and F1
            # are not estimable without real examples of that class.
            "precision": round(float(p[i]), 4) if predictions else "N/A",
            "recall": round(float(r[i]), 4) if s else "N/A",
            "f1": round(float(f[i]), 4) if s else "N/A",
        })

    # Macro and weighted averages include only human-supported classes.
    present = [i for i, count in enumerate(support) if count > 0]
    macro_f1 = sum(float(f[i]) for i in present) / len(present)
    macro_precision = sum(float(p[i]) for i in present) / len(present)
    macro_recall = sum(float(r[i]) for i in present) / len(present)
    weighted_f1 = sum(float(f[i]) * int(support[i]) for i in present) / n
    accuracy = accuracy_score(truth, preds)
    baseline = truth.count("neutral") / n
    summary = {
        "scope": scope,
        "evaluable": n,
        "correct": sum(a == b for a, b in zip(truth, preds)),
        "accuracy": round(float(accuracy), 4),
        "macro_precision_supported_classes": round(macro_precision, 4),
        "macro_recall_supported_classes": round(macro_recall, 4),
        "macro_f1_supported_classes": round(macro_f1, 4),
        "weighted_f1_supported_classes": round(weighted_f1, 4),
        "always_neutral_accuracy": round(baseline, 4),
        "classes_with_human_support": ", ".join(LABELS[i] for i in present),
    }
    matrix = confusion_matrix(truth, preds, labels=LABELS)
    matrix_rows = []
    for i, actual in enumerate(LABELS):
        for j, predicted in enumerate(LABELS):
            matrix_rows.append({"scope": scope, "actual": actual,
                                "predicted": predicted, "count": int(matrix[i, j])})
    return summary, metrics, matrix_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate V3 on annotated Eddsworld comments")
    parser.add_argument("--input", type=Path,
                        default=Path("results/error_analysis/v3_comment_review.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/error_analysis"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Missing input: {args.input}. First run analyze_model_errors.py")

    data = read_csv(args.input)
    required = {"episode_title", "human_sentiment", "predicted_sentiment"}
    missing = required - set(data.columns)
    if missing:
        parser.error("Missing columns: " + ", ".join(sorted(missing)))

    for column in ("human_sentiment", "predicted_sentiment"):
        data[column] = data[column].str.strip().str.lower()
    # The review CSV should already contain only evaluable rows.
    unexpected_human = data.loc[~data.human_sentiment.isin(LABELS), "human_sentiment"].unique()
    unexpected_predictions = data.loc[~data.predicted_sentiment.isin(LABELS), "predicted_sentiment"].unique()
    if len(unexpected_human) or len(unexpected_predictions):
        parser.error(f"Invalid/unevaluable labels in review file. Human: {unexpected_human}; "
                     f"Predictions: {unexpected_predictions}. Recreate the review CSV if needed.")
    if data.empty:
        parser.error("Review CSV has no evaluable comments.")
    if (data.episode_title.str.strip() == "").any():
        parser.error("Some rows have no episode_title")
    if "comment_id" in data and data.duplicated(["episode_title", "comment_id"]).any():
        parser.error("Duplicate episode/comment_id pairs detected; fix input before calculating metrics")

    summaries, per_class, matrices = [], [], []
    for scope, frame in [("ALL EPISODES", data), *list(data.groupby("episode_title", sort=False))]:
        summary, details, matrix = evaluate(frame, scope)
        summaries.append(summary)
        per_class.extend(details)
        matrices.extend(matrix)
        print(f"{scope}: accuracy {summary['accuracy']:.1%}, "
              f"macro-F1 (supported classes) {summary['macro_f1_supported_classes']:.3f}, "
              f"neutral-only baseline {summary['always_neutral_accuracy']:.1%} "
              f"(n={summary['evaluable']})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "v3_metrics_summary.csv": pd.DataFrame(summaries),
        "v3_metrics_per_class.csv": pd.DataFrame(per_class),
        "v3_confusion_matrix_long.csv": pd.DataFrame(matrices),
    }
    for name, frame in files.items():
        target = args.output_dir / name
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        print("Saved:", target)

    print("\nIMPORTANT: Negative-class recall/F1 = N/A where there are zero human negative examples.")
    print("Macro metrics above average only classes present in the human labels; "
          "these are exploratory results, not an independent V4 test.")


if __name__ == "__main__":
    main()
