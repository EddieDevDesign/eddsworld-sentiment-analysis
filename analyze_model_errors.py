"""Combine human-reviewed evaluation CSVs and inspect V3 classification errors.

Usage (from the Python project root):
    python analyze_model_errors.py
    python analyze_model_errors.py --inputs data/wtfuture_evaluation_v3.csv data/fun_dead_evaluation.csv

This script never modifies the source evaluation files.
"""

import argparse
from pathlib import Path

import pandas as pd

VALID_LABELS = {"negative", "neutral", "positive"}
EPISODES = {
    "wtfuture": ("WTFuture", "Classic"),
    "hammer_and_fail_part1": ("Hammer & Fail (Part 1)", "Classic"),
    "the_end_part2": ("The End (Part 2)", "Legacy"),
    "fun_dead": ("Fun Dead", "Legacy"),
    "the_beaster_bunny": ("The Beaster Bunny", "Beyond"),
    "surf_and_turf_wars_part1": ("Surf & Turf Wars (Part 1)", "Beyond"),
}


def read_csv(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def discover_files(folder):
    # Prefer V3-specific evaluation files when both original and variant files exist.
    available = list(folder.rglob("*_evaluation.csv")) + list(folder.rglob("*_evaluation_v3.csv"))
    selected = {}
    for episode_id in EPISODES:
        candidates = [p for p in available if p.name.lower() in {
            f"{episode_id}_evaluation.csv", f"{episode_id}_evaluation_v3.csv"
        }]
        if candidates:
            candidates.sort(key=lambda p: (p.stem.endswith("_v3"), str(p)), reverse=True)
            selected[episode_id] = candidates[0]
    return selected


def main():
    parser = argparse.ArgumentParser(description="Prepare V3 classification error review across episodes")
    parser.add_argument("--data-dir", default="data", help="Directory containing evaluation files")
    parser.add_argument("--inputs", nargs="+", type=Path, help="Explicit evaluation CSV files; overrides discovery")
    parser.add_argument("--output-dir", default="results/error_analysis", help="Where new CSVs are saved")
    args = parser.parse_args()

    if args.inputs:
        inputs = {}
        for path in args.inputs:
            episode_id = next((key for key in EPISODES if path.name.lower().startswith(key + "_evaluation")), None)
            if episode_id is None:
                parser.error(f"Cannot identify episode from {path.name}; expected one of: {', '.join(EPISODES)}")
            if episode_id in inputs:
                parser.error(f"More than one evaluation file provided for {episode_id}")
            inputs[episode_id] = path
    else:
        inputs = discover_files(Path(args.data_dir))

    if not inputs:
        parser.error("No evaluation CSV files found. Try --inputs with your exact filenames.")

    missing = set(EPISODES) - set(inputs)
    if missing:
        print("WARNING: Evaluation files not found for:", ", ".join(sorted(missing)))
        print("Files discovered:", ", ".join(f"{key}: {path}" for key, path in inputs.items()))

    rows = []
    stats = []
    for episode_id, (episode_title, era) in EPISODES.items():
        if episode_id not in inputs:
            continue
        path = inputs[episode_id]
        if not path.is_file():
            raise FileNotFoundError(path)
        df = read_csv(path)
        required = {"comment_id", "comment_text", "human_sentiment", "predicted_sentiment"}
        missing_columns = required - set(df.columns)
        if missing_columns:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing_columns))}")

        human = df["human_sentiment"].str.strip().str.lower()
        predicted = df["predicted_sentiment"].str.strip().str.lower()
        reviewed = human.isin(VALID_LABELS | {"unclear"})
        unexpected = human.ne("") & ~reviewed
        if unexpected.any():
            bad = human[unexpected].unique().tolist()
            raise ValueError(f"{path}: unexpected human labels: {bad}")
        evaluable = human.isin(VALID_LABELS)
        invalid_prediction = evaluable & ~predicted.isin(VALID_LABELS)
        if invalid_prediction.any():
            raise ValueError(f"{path}: missing or invalid predictions on {int(invalid_prediction.sum())} evaluable rows")
        if df.loc[evaluable, "comment_id"].duplicated().any():
            raise ValueError(f"{path}: duplicate evaluable comment IDs")

        correct_count = 0
        incorrect_count = 0
        for i in df.index[evaluable]:
            actual = human.loc[i]
            prediction = predicted.loc[i]
            correct = actual == prediction
            correct_count += int(correct)
            incorrect_count += int(not correct)
            rows.append({
                "episode_id": episode_id,
                "episode_title": episode_title,
                "era": era,
                "comment_id": df.at[i, "comment_id"],
                "comment_text": df.at[i, "comment_text"],
                "human_sentiment": actual,
                "predicted_sentiment": prediction,
                "predicted_confidence": df.at[i, "predicted_confidence"] if "predicted_confidence" in df else "",
                "is_correct": "yes" if correct else "no",
                "error_direction": "" if correct else f"{actual} -> {prediction}",
                "comment_type": "",  # manually review both correct and incorrect rows
                "error_reason": "",  # reviewer notes about why V3 may have struggled
                "review_notes": "",
            })

        n = int(evaluable.sum())
        stats.append({
            "episode_id": episode_id,
            "episode_title": episode_title,
            "era": era,
            "human_reviewed": int(reviewed.sum()),
            "human_unclear": int((human == "unclear").sum()),
            "human_evaluable": n,
            "correct": correct_count,
            "incorrect": incorrect_count,
            "accuracy": round(correct_count / n, 4) if n else "",
        })
        print(f"{episode_title}: {n} evaluable, {correct_count} correct, {incorrect_count} incorrect")

    if not rows:
        parser.error("No evaluable comments were found in the selected files.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail = detail.sort_values(["is_correct", "era", "episode_title", "comment_id"], ascending=[True, True, True, True])
    detail_file = out_dir / "v3_comment_review.csv"
    summary_file = out_dir / "v3_error_summary.csv"
    directions_file = out_dir / "v3_error_directions.csv"
    detail.to_csv(detail_file, index=False, encoding="utf-8-sig")
    pd.DataFrame(stats).to_csv(summary_file, index=False, encoding="utf-8-sig")
    (detail[detail["is_correct"] == "no"]
        .groupby(["era", "episode_title", "error_direction"])
        .size().reset_index(name="count")
        .to_csv(directions_file, index=False, encoding="utf-8-sig"))

    errors = int((detail["is_correct"] == "no").sum())
    print(f"\nTOTAL: {len(detail)} evaluable, {errors} incorrect, {len(detail)-errors} correct")
    print("Saved:", detail_file, summary_file, directions_file, sep="\n  ")
    print("NOTE: Keep source labels unchanged; add secondary comment-type tags only in the review CSV.")


if __name__ == "__main__":
    main()
