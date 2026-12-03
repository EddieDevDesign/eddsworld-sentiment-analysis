"""Combine V3 Eddsworld sentiment predictions and human labels for the dashboard.

Run from the project root: python build_master_dataset.py
Requires pandas (already installed).
"""
from pathlib import Path
import pandas as pd

DATA = Path('data')
OUTPUT = DATA / 'dashboard'
OUTPUT.mkdir(parents=True, exist_ok=True)

EPISODES = [
    {
        'episode_id': 'wtfuture', 'title': 'WTFuture', 'era': 'Classic',
        'predictions': ['wtfuture_predictions_v3.csv'],
        'evaluation': ['wtfuture_evaluation_v3.csv', 'wtfuture_evaluation.csv'],
    },
    {
        'episode_id': 'the_end_part2', 'title': 'The End (Part 2)', 'era': 'Legacy',
        'predictions': ['the_end_part2_predictions_v3.csv', 'legacy_predictions_v3.csv'],
        'evaluation': ['the_end_part2_evaluation.csv', 'legacy_evaluation.csv'],
    },
    {
        'episode_id': 'the_beaster_bunny', 'title': 'The Beaster Bunny', 'era': 'Beyond',
        'predictions': ['the_beaster_bunny_predictions_v3.csv', 'beyond_predictions_v3.csv'],
        'evaluation': ['the_beaster_bunny_evaluation.csv', 'beyond_evaluation.csv'],
    },
    {
        'episode_id': 'hammer_and_fail_part1', 'title': 'Hammer & Fail (Part 1)', 'era': 'Classic',
        'predictions': ['hammer_and_fail_part1_predictions_v3.csv', 'hammer_and_fail_part1_predictions_v3.csv'],
        'evaluation': ['hammer_and_fail_part1_evaluation.csv', 'hammer_and_fail_part1_evaluation.csv'],
    },
    {
        'episode_id': 'fun_dead', 'title': 'Fun Dead', 'era': 'Legacy',
        'predictions': ['fun_dead_predictions_v3.csv', 'fun_dead_predictions_v3.csv'],
        'evaluation': ['fun_dead_evaluation.csv', 'fun_dead_evaluation.csv'],
    },
    {
        'episode_id': 'surf_and_turf_wars_part1', 'title': 'Surf & Turf Wars (Part 1)', 'era': 'Beyond',
        'predictions': ['surf_and_turf_wars_part1_predictions_v3.csv', 'surf_and_turf_wars_part1_predictions_v3.csv'],
        'evaluation': ['surf_and_turf_wars_part1_evaluation.csv', 'surf_and_turf_wars_part1_evaluation.csv'],
    },
    


]

LABELS = ('negative', 'neutral', 'positive')


def find_file(candidates):
    for name in candidates:
        path = DATA / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find any of: {', '.join(str(DATA / name) for name in candidates)}"
    )


def read_csv(path):
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)


all_comments = []
summaries = []
for episode in EPISODES:
    predictions_file = find_file(episode['predictions'])
    evaluation_file = find_file(episode['evaluation'])
    predictions = read_csv(predictions_file)
    evaluation = read_csv(evaluation_file)

    needed_predictions = {'comment_id', 'comment_text', 'predicted_sentiment'}
    needed_evaluation = {'comment_id', 'human_sentiment'}
    if not needed_predictions.issubset(predictions.columns):
        raise ValueError(f'{predictions_file}: missing {needed_predictions - set(predictions.columns)}')
    if not needed_evaluation.issubset(evaluation.columns):
        raise ValueError(f'{evaluation_file}: missing {needed_evaluation - set(evaluation.columns)}')
    if predictions['comment_id'].duplicated().any() or evaluation['comment_id'].duplicated().any():
        raise ValueError(f'Duplicate comment IDs found in {predictions_file} or {evaluation_file}')
    if not set(evaluation['comment_id']).issubset(set(predictions['comment_id'])):
        raise ValueError(f'{evaluation_file}: evaluation IDs missing from predictions; check episode files')

    human = evaluation[['comment_id', 'human_sentiment']].copy()
    human['human_sentiment'] = human['human_sentiment'].str.strip().str.lower()
    valid_human = set(LABELS) | {'unclear', ''}
    if not human['human_sentiment'].isin(valid_human).all():
        raise ValueError(f'{evaluation_file}: unknown human sentiment label detected')
    if (human['human_sentiment'] == '').any():
        print(f"WARNING: {episode['title']} has unfilled human labels")

    # Drop blank original 'sentiment' field if present, keeping V3 predictions.
    predictions = predictions.drop(columns=['human_sentiment', 'sentiment'], errors='ignore')
    merged = predictions.merge(human, on='comment_id', how='left', validate='one_to_one')
    merged['human_sentiment'] = merged['human_sentiment'].fillna('')
    merged.insert(0, 'episode_id', episode['episode_id'])
    merged.insert(1, 'episode_title', episode['title'])
    merged.insert(2, 'era', episode['era'])
    merged['human_reviewed'] = merged['comment_id'].isin(set(evaluation['comment_id']))
    merged['evaluable'] = merged['human_sentiment'].isin(LABELS)
    merged['prediction_correct'] = merged['evaluable'] & (merged['human_sentiment'] == merged['predicted_sentiment'])
    all_comments.append(merged)

    reviewed = merged[merged['human_reviewed']]
    evaluable = merged[merged['evaluable']]
    summary = {
        'episode_id': episode['episode_id'],
        'episode_title': episode['title'],
        'era': episode['era'],
        'comments_collected': len(merged),
        'human_reviewed': len(reviewed),
        'human_unlabeled': int((reviewed['human_sentiment'] == '').sum()),
        'human_unclear': int((reviewed['human_sentiment'] == 'unclear').sum()),
        'human_evaluable': len(evaluable),
        'model_v3_accuracy_on_evaluable': round(float(evaluable['prediction_correct'].mean()), 4) if len(evaluable) else None,
    }
    for label in LABELS:
        summary[f'predicted_{label}'] = int((merged['predicted_sentiment'] == label).sum())
        summary[f'human_{label}'] = int((reviewed['human_sentiment'] == label).sum())
    summaries.append(summary)
    print(f"{episode['title']}: {len(merged)} comments, {len(reviewed)} annotated, {len(evaluable)} evaluable")

master = pd.concat(all_comments, ignore_index=True)
if master.duplicated(['episode_id', 'comment_id']).any():
    raise ValueError('Duplicate episode/comment combination detected')
summary_df = pd.DataFrame(summaries)
master.to_csv(OUTPUT / 'eddsworld_comments_master.csv', index=False, encoding='utf-8-sig')
summary_df.to_csv(OUTPUT / 'eddsworld_episode_summary.csv', index=False, encoding='utf-8-sig')
summary_df.to_json(OUTPUT / 'eddsworld_episode_summary.json', orient='records', force_ascii=False, indent=2)
print(f'\nSaved {len(master)} comments and {len(summary_df)} summaries to {OUTPUT.resolve()}')
