"""Probe V3 sentiment predictions with controlled text variations.

Run from your Eddsworld project's root:
    python test_v3_emoticons.py

Optional:
    python test_v3_emoticons.py --model models/sentiment_model_v3.joblib \
        --output results/error_analysis/v3_emoticon_experiment.csv

This is exploratory sensitivity analysis, not a labeled evaluation set.
"""

import argparse
import csv
from pathlib import Path

import joblib


# Each experiment changes only the feature named in its 'factor' column.
# The 'control' in each group is the comparison reference.
TEST_GROUPS = [
    {
        "group": "Matt leaves / emoticon",
        "factor": "ending",
        "variants": [
            ("control", "Welp, Matt left"),
            ("sad emoticon", "Welp, Matt left :("),
            ("happy emoticon", "Welp, Matt left :)"),
            ("neutral emoticon", "Welp, Matt left :|"),
            ("uncertain emoticon", "Welp, Matt left :/"),
            ("crying emoji", "Welp, Matt left 😭"),
            ("skull emoji", "Welp, Matt left 💀"),
            ("wilted rose emoji", "Welp, Matt left 🥀"),
        ],
    },
    {
        "group": "Matt leaves / wording",
        "factor": "opening",
        "variants": [
            ("control", "Matt left :("),
            ("welp", "Welp, Matt left :("),
            ("oh", "Oh, Matt left :("),
            ("sadness explicitly stated", "I'm sad Matt left :("),
        ],
    },
    {
        "group": "Character name / emoticon",
        "factor": "name",
        "variants": [
            ("control", "Welp, Matt left :("),
            ("Tom", "Welp, Tom left :("),
            ("Edd", "Welp, Edd left :("),
            ("Tord", "Welp, Tord left :("),
            ("someone", "Welp, someone left :("),
        ],
    },
    {
        "group": "Observation / emoticon",
        "factor": "ending",
        "variants": [
            ("control", "Eduardo appeared"),
            ("sad emoticon", "Eduardo appeared :("),
            ("happy emoticon", "Eduardo appeared :)"),
            ("skull emoji", "Eduardo appeared 💀"),
        ],
    },
    {
        "group": "Clear praise / emoticon",
        "factor": "ending",
        "variants": [
            ("control", "This episode is amazing"),
            ("sad emoticon", "This episode is amazing :("),
            ("happy emoticon", "This episode is amazing :)"),
        ],
    },
    {
        "group": "Clear criticism / emoticon",
        "factor": "ending",
        "variants": [
            ("control", "This episode is terrible"),
            ("sad emoticon", "This episode is terrible :("),
            ("happy emoticon", "This episode is terrible :)"),
        ],
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="models/sentiment_model_v3.joblib",
        help="Path to the saved, trained V3 sklearn pipeline (default: %(default)s)",
    )
    parser.add_argument(
        "--output", default="results/error_analysis/v3_emoticon_experiment.csv",
        help="Where to save results (default: %(default)s)",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}. Run from the main project folder, or specify --model.")

    # Only load joblib files you created or explicitly trust: pickle-based formats
    # can execute code during loading.
    model = joblib.load(model_path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        parser.error("The loaded model needs predict_proba() and classes_.")

    classes = [str(name) for name in model.classes_]
    expected = {"negative", "neutral", "positive"}
    if set(classes) != expected:
        parser.error(f"Unexpected model classes: {classes}; expected {sorted(expected)}")

    samples = [
        (group["group"], group["factor"], variant, text)
        for group in TEST_GROUPS
        for variant, text in group["variants"]
    ]
    texts = [sample[3] for sample in samples]
    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)
    class_index = {name: i for i, name in enumerate(classes)}

    rows = []
    for (group, factor, variant, sentence), label, probs in zip(samples, predictions, probabilities):
        rows.append({
            "test_group": group,
            "changed_factor": factor,
            "variant": variant,
            "comment_text": sentence,
            "predicted_sentiment": str(label),
            "predicted_confidence": round(float(max(probs)), 4),
            "p_negative": round(float(probs[class_index["negative"]]), 4),
            "p_neutral": round(float(probs[class_index["neutral"]]), 4),
            "p_positive": round(float(probs[class_index["positive"]]), 4),
        })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Loaded V3 from: {model_path}")
    print(f"Model classes: {', '.join(classes)}")
    print(f"Tested {len(rows)} text variants across {len(TEST_GROUPS)} groups.\n")

    current_group = None
    for row in rows:
        if row["test_group"] != current_group:
            current_group = row["test_group"]
            print(f"\n{current_group}")
            print("-" * len(current_group))
        print(
            f"{row['variant']:<27} -> {row['predicted_sentiment']:<8} "
            f"(negative={row['p_negative']:.3f}, "
            f"neutral={row['p_neutral']:.3f}, "
            f"positive={row['p_positive']:.3f})"
        )

    print(f"\nSaved: {output}")
    print("NOTE: These are model probabilities, not human sentiment labels or causal proof.")


if __name__ == "__main__":
    main()
