"""Controlled probes of reference spotting and slang in the Eddsworld V3 model.

Run from the Python project root:
    python test_v3_references_slang.py

This is a sensitivity probe, NOT an accuracy evaluation or proof of causal
feature importance. Texts are constructed examples, not real sampled comments.
"""
from pathlib import Path
import argparse
import csv
import sys

try:
    import joblib
except ImportError:
    sys.exit("Missing joblib. Activate your project virtual environment and install dependencies.")

# The first example in every group is the baseline for probability deltas.
# In each group, aim to vary one meaningful wording element at a time.
TEST_GROUPS = {
    "character_reference": [
        ("baseline", "Someone appears at 2:15."),
        ("Eduardo", "Eduardo appears at 2:15."),
        ("Matt", "Matt appears at 2:15."),
        ("Tom", "Tom appears at 2:15."),
        ("Edd", "Edd appears at 2:15."),
        ("Tord", "Tord appears at 2:15."),
    ],
    "reference_mention": [
        ("baseline", "There is something at 2:15."),
        ("reference", "There is a reference at 2:15."),
        ("callback", "There is a callback at 2:15."),
        ("easter egg", "There is an easter egg at 2:15."),
        ("joke", "There is a joke at 2:15."),
    ],
    "reference_evaluation": [
        ("baseline", "I noticed the reference at 2:15."),
        ("explicit praise", "I loved the reference at 2:15."),
        ("explicit criticism", "I hated the reference at 2:15."),
        ("excited reaction", "I noticed the reference at 2:15!"),
        ("caps", "I NOTICED THE REFERENCE AT 2:15."),
    ],
    "slang_character": [
        ("baseline", "Eduardo appeared in this episode."),
        ("goated", "Goated Eduardo appeared in this episode."),
        ("based", "Based Eduardo appeared in this episode."),
        ("mid", "Mid Eduardo appeared in this episode."),
        ("cringe", "Cringe Eduardo appeared in this episode."),
    ],
    "slang_scene": [
        ("baseline", "That scene was something."),
        ("peak", "That scene was peak."),
        ("fire", "That scene was fire."),
        ("mid", "That scene was mid."),
        ("cringe", "That scene was cringe."),
        ("goated", "That scene was goated."),
    ],
    "neutral_reference_with_reaction": [
        ("baseline", "I spotted Edd in the background."),
        ("lol", "I spotted Edd in the background lol."),
        ("bro", "I spotted Edd in the background bro."),
        ("skull", "I spotted Edd in the background 💀"),
        ("crying", "I spotted Edd in the background 😭"),
        ("explicit praise", "I spotted Edd in the background. Love it!"),
    ],
}

CLASSES = ("negative", "neutral", "positive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/sentiment_model_v3.joblib")
    parser.add_argument("--output", default="results/error_analysis/v3_reference_slang_experiment.csv")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        sys.exit(f"Model not found: {model_path}\nRun from the Python project root or supply --model.")

    model = joblib.load(model_path)  # Load only your own trusted model file.
    if not hasattr(model, "predict_proba"):
        sys.exit("The saved model does not support predict_proba().")
    classes = [str(x).lower() for x in model.classes_]
    if set(classes) != set(CLASSES):
        sys.exit(f"Unexpected classes: {classes}; expected {CLASSES}.")

    examples = [(group, variant, text, i == 0)
                for group, variants in TEST_GROUPS.items()
                for i, (variant, text) in enumerate(variants)]
    texts = [x[2] for x in examples]
    probabilities = model.predict_proba(texts)

    rows = []
    baselines = {}
    for (group, variant, comment, is_control), scores in zip(examples, probabilities):
        probs = dict(zip(classes, map(float, scores)))
        if is_control:
            baselines[group] = probs
        base = baselines[group]
        predicted = max(CLASSES, key=lambda c: probs[c])
        row = {
            "group": group,
            "variant": variant,
            "is_baseline": is_control,
            "comment_text": comment,
            "predicted_sentiment": predicted,
            "predicted_confidence": round(probs[predicted], 6),
        }
        for cls in CLASSES:
            row[f"p_{cls}"] = round(probs[cls], 6)
            row[f"delta_{cls}_vs_baseline"] = round(probs[cls] - base[cls], 6)
        rows.append(row)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Loaded V3 from: {model_path}")
    print(f"Model classes: {', '.join(classes)}")
    print(f"Tested {len(rows)} variants across {len(TEST_GROUPS)} groups.")
    for group in TEST_GROUPS:
        print(f"\n{group.replace('_', ' ').title()}\n{'-' * 45}")
        for r in (row for row in rows if row["group"] == group):
            print(
                f"{r['variant']:<21} -> {r['predicted_sentiment']:<8} "
                f"(neg={r['p_negative']:.3f}, neutral={r['p_neutral']:.3f}, "
                f"pos={r['p_positive']:.3f}; Δpos={r['delta_positive_vs_baseline']:+.3f})"
            )
    print(f"\nSaved: {out}")
    print("Note: These are controlled sensitivity probes, not model accuracy measurements.")


if __name__ == "__main__":
    main()
