"""Experimental V4: two-stage TF-IDF + Logistic Regression sentiment model.

Stage 1: neutral vs evaluative (positive or negative)
Stage 2: positive vs negative, only when stage 1 predicts evaluative

Examples from project root (PowerShell):
    python train_model_v4.py --input data/youtube-comments-sentiment.csv

This does not train on Eddsworld evaluation comments or overwrite V3.
The 6-episode evaluation is exploratory because those labels have informed design.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

LABELS = ['negative', 'neutral', 'positive']


def features():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000)),
        ('character', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                      min_df=2, max_features=50000, sublinear_tf=True)),
    ])


def make_stage():
    return Pipeline([
        ('features', features()),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced')),
    ])


def predict_two_stage(model, texts):
    """Produce one of three labels from both binary stages."""
    texts = list(texts)
    gate = model['gate'].predict(texts)
    labels = np.full(len(texts), 'neutral', dtype=object)
    indices = np.flatnonzero(gate == 'evaluative')
    if len(indices):
        polarity = model['polarity'].predict([texts[i] for i in indices])
        labels[indices] = polarity
    return labels


def metrics(y, pred, name):
    present = [c for c in LABELS if c in set(y)]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=present, zero_division=0)
    print(f'\n{name} (n={len(y)})')
    print(f'Accuracy: {accuracy_score(y, pred):.4f}')
    print(f'Supported-class macro-F1: {np.mean(f):.4f} ({", ".join(present)})')
    for c, pi, ri, fi, si in zip(present, p, r, f, s):
        print(f'  {c:8} precision={pi:.3f}, recall={ri:.3f}, F1={fi:.3f}, support={si}')
    if 'negative' not in present:
        print('  WARNING: No human negative examples; negative recall and F1 cannot be assessed.')
    print('Confusion matrix (rows=human, columns=predicted; negative/neutral/positive):')
    print(confusion_matrix(y, pred, labels=LABELS))
    return {
        'scope': name, 'n': len(y), 'accuracy': round(float(accuracy_score(y, pred)), 4),
        'macro_f1_supported': round(float(np.mean(f)), 4),
        'supported_classes': ', '.join(present),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=Path('data/youtube-comments-sentiment.csv'))
    ap.add_argument('--sample-size', type=int, default=15000)
    ap.add_argument('--model', type=Path, default=Path('models/sentiment_model_v4.joblib'))
    ap.add_argument('--review', type=Path, default=Path('results/error_analysis/v3_comment_review.csv'))
    ap.add_argument('--output-dir', type=Path, default=Path('results/v4'))
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f'Training file not found: {args.input}')
    print('Reading training dataset...')
    df = pd.read_csv(args.input, usecols=['CommentText', 'Sentiment'], encoding='utf-8-sig')
    df = df.dropna(subset=['CommentText', 'Sentiment']).copy()
    df['CommentText'] = df['CommentText'].astype(str).str.strip()
    df['Sentiment'] = df['Sentiment'].astype(str).str.strip().str.lower()
    df = df[df['CommentText'].ne('') & df['Sentiment'].isin(LABELS)].copy()
    # Follow V3's basic normalization and remove contradictory / duplicate text.
    df['normalized'] = df['CommentText'].str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    conflicts = df.groupby('normalized')['Sentiment'].nunique()
    df = df[~df['normalized'].isin(conflicts[conflicts > 1].index)]
    df = df.drop_duplicates(subset=['normalized'])
    if args.sample_size > 0 and len(df) > args.sample_size:
        _, df = train_test_split(df, test_size=args.sample_size, stratify=df['Sentiment'], random_state=42)
    train, test = train_test_split(df, test_size=0.20, stratify=df['Sentiment'], random_state=42)
    print(f'Using {len(train)} training and {len(test)} held-out external examples.')
    print('Training Stage 1: neutral vs evaluative...')
    gate = make_stage()
    gate_labels = np.where(train['Sentiment'].to_numpy() == 'neutral', 'neutral', 'evaluative')
    gate.fit(train['CommentText'], gate_labels)
    print('Training Stage 2: positive vs negative...')
    polarity = make_stage()
    opinion = train[train['Sentiment'].isin(['positive', 'negative'])]
    if opinion['Sentiment'].nunique() != 2:
        ap.error('Training data must contain both positive and negative examples.')
    polarity.fit(opinion['CommentText'], opinion['Sentiment'])
    model = {'version': 'V4-two-stage-v1', 'gate': gate, 'polarity': polarity,
             'architecture': 'neutral-vs-evaluative then positive-vs-negative'}
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f'Saved V4: {args.model}')
    rows = []
    ext_pred = predict_two_stage(model, test['CommentText'])
    rows.append(metrics(test['Sentiment'].tolist(), ext_pred.tolist(), 'External held-out test'))

    if args.review.is_file():
        review = pd.read_csv(args.review, encoding='utf-8-sig', dtype=str, keep_default_na=False)
        required = {'comment_text', 'human_sentiment', 'predicted_sentiment', 'episode_title'}
        if not required.issubset(review.columns):
            ap.error(f'Review file missing columns: {sorted(required - set(review.columns))}')
        review['human_sentiment'] = review['human_sentiment'].str.strip().str.lower()
        review = review[review['human_sentiment'].isin(LABELS)].copy()
        if review.empty:
            ap.error('Review file has no evaluable human-labeled examples.')
        review['v4_predicted_sentiment'] = predict_two_stage(model, review['comment_text']).tolist()
        review['v3_correct'] = review['human_sentiment'].eq(review['predicted_sentiment'].str.lower().str.strip())
        review['v4_correct'] = review['human_sentiment'].eq(review['v4_predicted_sentiment'])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / 'v3_v4_comment_comparison.csv'
        review.to_csv(output, index=False, encoding='utf-8-sig')
        print(f'\nSaved side-by-side predictions: {output}')
        rows.append(metrics(review['human_sentiment'].tolist(), review['predicted_sentiment'].str.lower().str.strip().tolist(), 'V3: Eddsworld exploratory'))
        rows.append(metrics(review['human_sentiment'].tolist(), review['v4_predicted_sentiment'].tolist(), 'V4: Eddsworld exploratory'))
        for title, group in review.groupby('episode_title', sort=False):
            rows.append(metrics(group['human_sentiment'].tolist(), group['v4_predicted_sentiment'].tolist(), f'V4: {title}'))
    else:
        print(f'\nReview CSV not found ({args.review}); skipping the Eddsworld comparison.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / 'v4_metrics_summary.csv', index=False, encoding='utf-8-sig')
    print(f'Saved metrics summary: {args.output_dir / "v4_metrics_summary.csv"}')
    print('\nNOTE: Two-stage V4 is a hypothesis, not yet a demonstrated improvement.')
    print('Eddsworld results are exploratory, not an independent generalization test.')


if __name__ == '__main__':
    main()
