# Eddsworld YouTube Comment Sentiment Analysis

An exploratory Data Science project investigating how traditional machine-learning sentiment classifiers handle informal comments about **Eddsworld** episodes. It includes Python-based collection, annotation and evaluation workflows, and a React dashboard for visualizing results.

**Academic release:** December 2026. This release focuses on a reproducible research workflow and documented limitations; a future showcase version may extend the analysis.

## Research question

How effectively can TF-IDF and Logistic Regression classify positive, neutral, and negative sentiment in Eddsworld YouTube comments, and what errors arise from fandom-specific language?

## Project scope

- **6 episodes** spanning Classic, Legacy, and Beyond (2 per era)
- **1,200** public top-level YouTube comments collected (200 per episode)
- **600** comments manually reviewed (100 per episode)
- **484** evaluable labels: **411 neutral**, **73 positive**, **0 negative**
- **116** comments labeled *unclear* and excluded from sentiment accuracy/F1 calculations
- **15,000** sampled external labeled YouTube comments: **12,000** for model training and **3,000** held out for external testing

Episodes: **WTFuture**, **Hammer & Fail (Part 1)**, **The End (Part 2)**, **Fun Dead**, **The Beaster Bunny**, and **Surf & Turf Wars (Part 1)**.

## Models

| Model | Approach | External held-out accuracy |
| --- | --- | ---: |
| V1 | Word TF-IDF (1–2 grams) + balanced Logistic Regression | 61.8% |
| V2 | Character TF-IDF (3–5 grams) + Logistic Regression | 62.6% |
| V2 Balanced | Character TF-IDF + balanced Logistic Regression | 62.5% |
| **V3 (selected)** | Combined word + character TF-IDF + balanced Logistic Regression | **63.5%** |
| V4 | Two-stage Logistic Regression: neutral/evaluative, then positive/negative | 61.33% |

V3 remains the dashboard model. V4 is a documented experiment, not a replacement. The external figures reflect recorded experiments; treat direct comparisons cautiously unless their exact sample/test indices are verified to match.

### Post-audit Eddsworld evaluation (484 comments)

| Metric | V3 | V4 |
| --- | ---: | ---: |
| Accuracy | **72.93%** | 71.69% |
| Supported-class macro-F1 (neutral, positive) | **0.6834** | 0.6579 |
| Positive precision | **0.450** | 0.426 |
| Positive recall | **0.685** | 0.589 |
| Positive F1 | **0.543** | 0.494 |

An always-neutral baseline would achieve **84.92% accuracy** on this class-imbalanced sample. That is why per-class metrics and macro-F1 matter. The evaluation contains no human-labeled negative comments; **negative-class recall/F1 cannot be assessed** using these samples.

These are **exploratory** results: human annotations were audited after model errors had been inspected, and the same samples informed model development. Do not present them as an untouched independent test of generalization.

## Technology

- **Python:** pandas, scikit-learn, joblib, requests
- **Machine learning:** TF-IDF, Logistic Regression, confusion matrices, precision/recall/F1
- **Dashboard:** React, Vite, Recharts
- **Collection:** YouTube Data API v3

## Project organization

Actual filenames can vary between development stages; verify against the files in your submitted repository.

```text
eddsworld-sentiment-starter/
├── data/                          # local input, annotations and generated datasets
│   └── dashboard/                # generated CSV/JSON summaries
├── models/                        # trained model artifacts (if included)
├── results/
│   ├── error_analysis/           # V3 evaluation and error review
│   └── v4/                       # V3/V4 comparison
├── eddsworld-dashboard/
│   ├── public/data/              # JSON served by Vite
│   └── src/                      # React components
├── collect_comments.py
├── predict_comments.py
├── analyze_model_errors.py
├── evaluate_v3_metrics.py
├── build_master_dataset.py
├── train_model_v4.py
└── requirements.txt
```

## Local setup

### 1. Python environment

Open **PowerShell in the project root**:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the dataset and preprocessing pipeline, keep the expected files under `data/`. The external training CSV is expected at `data/youtube-comments-sentiment.csv`, with columns `CommentText` and `Sentiment`. Some scripts require additional packages already used in development; update `requirements.txt` before submission if your installed environment contains dependencies not listed there.

### 2. Regenerate evaluation and dashboard summaries

Using the **audited evaluation CSVs** and saved V3 predictions:

```powershell
python analyze_model_errors.py
python evaluate_v3_metrics.py
python build_master_dataset.py
Copy-Item "data/dashboard/eddsworld_episode_summary.json" "eddsworld-dashboard/public/data/eddsworld_episode_summary.json" -Force
```

**Important:** verify that the local `build_master_dataset.py` includes **all six episodes** and that each entry points to the active audited CSV, not a pre-audit file or backup. Preserve hand-edited review notes before rerunning scripts that overwrite output CSVs.

### 3. Run the React dashboard

```powershell
cd eddsworld-dashboard
npm install
npm run dev
```

Open the local URL printed by Vite (commonly `http://localhost:5173/`). The dashboard reads the generated episode summary JSON; it does not require collecting comments or retraining a model on each launch.

### 4. Check the production build

From `eddsworld-dashboard/`:

```powershell
npm run build
npm run preview
```

Confirm the preview displays all six episodes, their charts and model-comparison metrics.

## Optional: retrain experimental V4

From the Python project root:

```powershell
python train_model_v4.py --input "data/youtube-comments-sentiment.csv" --sample-size 15000
```

This saves `models/sentiment_model_v4.joblib` and creates side-by-side comparisons under `results/v4/`, provided `results/error_analysis/v3_comment_review.csv` exists. **V4 is not used to generate the dashboard's V3 episode predictions.**

## Annotation and analysis approach

Human labels include **positive**, **neutral**, **negative**, and **unclear**. Positive indicates explicit approval or enjoyment; neutral includes descriptive observations, quotations, references, and non-evaluative emotional context; negative indicates explicit dissatisfaction; unclear covers comments whose meaning cannot be reliably interpreted. The audit reviewed inconsistent assignments and retained backups of earlier versions.

Error analysis explored false sentiment predictions associated with episode quotations, fandom references, slang, unusual spelling, emoticons, and nostalgia. Exploratory controlled-text probes show sensitivity to wording but are not evidence of real-world generalization.

## Limitations and responsible use

- Public YouTube comments are a **nonrandom sample** and cannot represent all Eddsworld viewers.
- Only six episodes were analyzed; per-episode samples are relatively small.
- The audited fandom evaluation is heavily neutral and contains **no human-negative examples**.
- The Eddsworld evaluation set was reviewed during development; future work needs a fresh independent test set.
- The external training dataset and fandom comments can differ in language, labeling criteria, and context.
- Model predictions are **estimates**, not verified judgments of viewer opinion.
- Do not publish API keys, channel/user identifiers, or unnecessary personal data. Review YouTube API policies and the source dataset's license before publishing raw datasets or trained artifacts.

## Future work

Potential extensions include domain-adapted training, a genuinely independent labeled test set with negative examples, comparisons to established sentiment analyzers, and an interactive showcase demo. These are **future directions**, not features claimed in this academic release.

## Reproducibility notes

Record the versions of Python, dependencies, model files, annotation CSVs, and the exact test split for a reproducible submission. If raw datasets or large model artifacts cannot be redistributed, document how they are obtained and which generated outputs are included. Keep credentials out of Git and the README.
