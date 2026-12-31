# Eddsworld YouTube Comment Sentiment Analysis

An exploratory Data Science project investigating how traditional machine-learning sentiment classifiers interpret informal YouTube comments about **Eddsworld** episodes.

The project combines Python-based data collection, text preprocessing, machine learning, manual sentiment annotation, model evaluation, and an interactive React dashboard.

**Academic release:** December 2026 (completed and graded 100/100)  
**Current status:** Continued research, including an additional Eddsworld episode and a separate cross-series pilot evaluation.

The original six-episode results remain the frozen academic benchmark. Later experiments are documented separately, rather than silently changing the release metrics. A future showcase version may extend the work further.

---

## 1. Research Question

**How effectively can TF-IDF and Logistic Regression classify positive, neutral, and negative sentiment in Eddsworld YouTube comments, and what classification errors arise from fandom-specific language?**

The experiment focuses on the challenges of analyzing informal online discussions, including slang, character references, quotations, nostalgia, unusual spelling, and emotionally expressive comments.

## 2. Project Navigation

| Section | Description |
|---|---|
| [React Dashboard](./eddsworld-dashboard/) | Interactive sentiment visualizations |
| [Dashboard Source Code](./eddsworld-dashboard/src/) | React components and interface logic |
| [Research Results](./results/) | Evaluation metrics and error analysis |
| [Dashboard Data](./data/dashboard/) | Generated episode summaries |
| [Data Collection](./collect_comments.py) | YouTube comment collection |
| [V4 Training](./train_model_v4.py) | Experimental two-stage classifier |
| [Model Evaluation](./evaluate_v3_metrics.py) | Evaluation metrics |
| [Error Analysis](./analyze_model_errors.py) | Classification error analysis |
| [Dataset Preparation](./build_master_dataset.py) | Dashboard data generation |
| [Research Expansion](#research-expansion-post-academic-release) | New Eddsworld and cross-series evaluations |

## 3. Key Research Findings

**The figures in this section describe the original academic release, not the later expansion.**

The project analyzed **1,200 YouTube comments from six Eddsworld episodes** across three production eras.

Of these, **600 comments were manually annotated**, with **484 evaluable comments** following a consistency review.

Five machine-learning configurations were investigated, beginning with a word-level TF-IDF baseline and progressing to an experimental two-stage classifier.

**V3 was selected as the primary dashboard model**, achieving:

- Accuracy: **72.93%**
- Supported-class macro-F1: **0.6834**
- Positive precision: **0.450**
- Positive recall: **0.685**

The experimental V4 model achieved 71.69% accuracy and 0.6579 macro-F1 on the same revised evaluation set.

The findings highlight difficulties with neutral observations, fandom references, informal expressions, and context-dependent sentiment.

Although V4 introduced a more elaborate classification architecture, it did not outperform V3 overall.

These findings are exploratory and do not establish generalization to unseen fandom discussions.

## 4. Project Scope

**Academic-release scope:** The research covers three Eddsworld production eras, represented by two episodes each.

| Era | Episodes |
|---|---|
| Classic | WTFuture; Hammer & Fail (Part 1) |
| Legacy | The End (Part 2); Fun Dead |
| Beyond | The Beaster Bunny; Surf & Turf Wars (Part 1) |

### Dataset Summary

| Category | Number |
|---|---:|
| Collected YouTube comments | 1,200 |
| Manually annotated comments | 600 |
| Evaluable annotations | 484 |
| Neutral annotations | 411 |
| Positive annotations | 73 |
| Negative annotations | 0 |
| Unclear annotations | 116 |
| External training examples | 12,000 |
| External held-out test examples | 3,000 |

The external labeled YouTube dataset was used to train the machine-learning models.

The manually annotated Eddsworld comments were used for exploratory domain-specific evaluation.

Comments labeled *unclear* were excluded from sentiment classification metrics.

## 5. Technologies Used

### Python and Machine Learning

- Python
- pandas
- scikit-learn
- joblib
- requests
- TF-IDF vectorization
- Logistic Regression
- Classification reports and confusion matrices

### Web Dashboard

- React
- Vite
- JavaScript
- Recharts
- CSS

### Data Collection

- YouTube Data API v3

## 6. Machine Learning Methodology

### 6.1 Data Preparation

A separate labeled YouTube sentiment dataset was prepared for model training.

The preprocessing workflow included text cleaning, handling missing values, removing duplicate or conflicting examples, and sampling the training data.

A total of 15,000 examples were selected:

- 12,000 for model training
- 3,000 for external held-out evaluation

The Eddsworld comments were collected separately.

### 6.2 TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) transforms textual content into numerical features.

It considers how frequently a term appears in a document relative to its frequency across documents.

The experiments used:

- Word-level unigrams and bigrams
- Character-level n-grams
- Combined word and character representations

Character-level features were investigated because informal YouTube comments often contain spelling variations, abbreviations, and unconventional expressions.

### 6.3 Logistic Regression

Logistic Regression is a supervised classification algorithm.

In this project, it learns relationships between TF-IDF features and sentiment categories.

The primary sentiment labels are:

- Positive
- Neutral
- Negative

The earlier model versions used direct multiclass classification.

V4 investigated a two-stage approach.

## 7. Model Development

Five configurations were evaluated across four main model versions.

| Model | Approach | External Accuracy |
|---|---|---:|
| V1 | Word TF-IDF + balanced Logistic Regression | 61.8% |
| V2 | Character TF-IDF + Logistic Regression | 62.6% |
| V2 Balanced | Character TF-IDF + balanced Logistic Regression | 62.5% |
| **V3 (selected)** | Combined word and character TF-IDF + balanced Logistic Regression | **63.5%** |
| V4 | Two-stage Logistic Regression | 61.33% |

External accuracy figures are from recorded held-out experiments. Direct comparisons should be treated cautiously unless the exact test samples are confirmed to match.

### V1 — Word-Level Baseline

The initial classifier used word-level TF-IDF features, including individual words and pairs of consecutive words.

This provided a baseline for subsequent experiments.

### V2 — Character-Level Features

V2 replaced word-level features with character n-grams of lengths three to five.

The objective was to better represent spelling variations and informal language patterns.

### V2 Balanced — Class Weighting

This configuration retained character-level features but introduced balanced class weighting.

The purpose was to reduce the dominance of more frequently represented sentiment classes during training.

### V3 — Combined Features

V3 combined word-level and character-level TF-IDF features with balanced Logistic Regression.

This allowed the model to consider vocabulary and character patterns simultaneously.

V3 remains the selected model used for sentiment predictions in the dashboard.

### V4 — Two-Stage Classification

V4 tested a different classification architecture.

**Stage 1:** Distinguish neutral comments from evaluative comments.

**Stage 2:** Classify comments considered evaluative as positive or negative.

This experiment investigated whether separating sentiment detection from polarity classification could reduce incorrect non-neutral predictions.

The results showed that V4 did not outperform V3 overall on the revised Eddsworld evaluation set.

## 8. Eddsworld Evaluation Results

**Frozen academic-release comparison:** After the annotation consistency review, V3 and V4 were compared using the same 484 evaluable Eddsworld comments.

### V3 vs. V4

| Metric | V3 | V4 |
|---|---:|---:|
| Accuracy | **72.93%** | 71.69% |
| Supported-class macro-F1 | **0.6834** | 0.6579 |
| Positive precision | **0.450** | 0.426 |
| Positive recall | **0.685** | 0.589 |
| Positive F1 | **0.543** | 0.494 |
| Neutral F1 | 0.823 | 0.822 |

The supported-class macro-F1 averages results across the neutral and positive classes, the only classes represented in the human evaluation labels.

### Interpretation

V4 slightly reduced the number of neutral comments incorrectly predicted as positive.

However, it also failed to recognize more genuinely positive comments.

As a result, its positive recall and macro-F1 decreased.

V3 was retained because it achieved better overall supported-class macro-F1 and positive sentiment performance on this exploratory benchmark.

### Class Imbalance

Of the 484 evaluable comments:

- 411 were neutral.
- 73 were positive.
- None were labeled negative.

An always-neutral classifier would achieve approximately **84.92% accuracy** on this evaluation set.

However, such a classifier would have zero recall for positive comments.

This demonstrates why accuracy alone is insufficient for judging performance on heavily imbalanced data.

Precision, recall, and F1-score provide additional information about how the models handle each class.

## 9. Human Annotation Process

A subset of 100 comments from each episode was manually reviewed.

Each comment received one of four labels.

| Label | Definition |
|---|---|
| Positive | Explicit enjoyment, approval, appreciation, or praise |
| Neutral | Descriptive observations, quotations, references, or non-evaluative statements |
| Negative | Explicit criticism, dissatisfaction, or disapproval |
| Unclear | Comments whose meaning could not be reliably interpreted |

### Annotation Consistency Review

The annotations were reviewed for consistency after preliminary model error analysis.

This process identified cases such as:

- Explicit praise originally labeled neutral
- Recognizable quotations originally labeled unclear
- Nostalgic statements incorrectly interpreted as positive evaluations
- Fictional dialogue mistaken for genuine negative sentiment

Earlier annotation versions were preserved separately.

Because the review took place after inspecting model predictions and errors, the revised evaluation set is considered exploratory rather than an independent untouched test set.

## 10. Error Analysis

Model errors were investigated to better understand how traditional sentiment classification handles fandom-specific communication.

### Fandom References

Character names, episode quotations, and recurring jokes may carry meanings that are not apparent from their words alone.

A reference may be neutral even when the phrase contains strongly emotional language.

### Slang and Informal Expressions

Internet slang, abbreviations, repeated characters, and unusual spelling can influence predicted sentiment.

Expressions of approval may not resemble conventional positive sentences.

### Nostalgia and Emotional Context

A comment expressing sadness, nostalgia, or grief does not necessarily indicate dissatisfaction with the episode.

Likewise, an excited reference to a character does not automatically constitute praise.

### Neutral Observations

Many comments describe scenes, mention timestamps, or identify references without evaluating the episode.

These comments contribute to the difficulty of separating neutral statements from genuinely positive or negative opinions.

### Controlled Text Experiments

Additional exploratory tests examined how changes in emoticons, wording, slang, and character references affected V3 predictions.

These experiments were designed to investigate model sensitivity.

They are not substitutes for evaluation on independently labeled real-world comments.

## Research Expansion (Post-Academic Release)

Following the university presentation, development continued with a new Eddsworld episode and the first evaluation on a different indie animation. **The same saved V3 classifier was used without retraining** for these tests. Their results are reported separately from the six-episode benchmark above.

### Expansion datasets

| Evaluation cohort | Collected | Manually annotated | Evaluable | Neutral | Positive | Negative | Unclear |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eddsworld: *Spares* (Classic) | 200 | 100 | 85 | 71 | 13 | 1 | 15 |
| *Next Friday: Magical Meow Meow* pilot (post-review) | 200 | 100 | 94 | 62 | 32 | 0 | 6 |

The *Next Friday* pilot is an **independent series**, not an Eddsworld episode. Its annotations, prediction outputs, and evaluation reports are kept in separate paths. It has not been mixed into the Eddsworld dashboard or used to retrain V3.

### Frozen V3 results by cohort

| Metric | Original six Eddsworld episodes (revised labels) | *Spares* (first pass) | *Next Friday* (first pass) | *Next Friday* (post-review) |
|---|---:|---:|---:|---:|
| Evaluable comments | 484 | 85 | 94 | 94 |
| Correct predictions | 353 | 64 | 67 | 69 |
| Accuracy | 72.93% | 75.29% | 71.28% | 73.40% |
| Neutral F1 | 0.823 | 0.835 | 0.772 | 0.786 |
| Positive F1 | 0.543 | 0.759 | 0.754 | 0.794 |
| Neutral/positive macro-F1* | 0.6834 | ~0.797 | ~0.763 | ~0.790 |

*The neutral/positive macro-F1 is shown to aid comparison of those two classes across cohorts. **Spares also contains one human-labeled negative example**: its full three-class macro-F1 was 0.531 because the model did not correctly identify that one example. The single negative example is insufficient to characterize negative-class performance. Next Friday has no human-negative examples; its classification report's three-class macro-F1 of 0.526 after review includes an unsupported negative class and should not be confused with the two-class figure above.*

### Spares: quotation and sentiment-target errors

V3 made 21 mistakes on 85 evaluable *Spares* comments: 13 neutral → negative, five neutral → positive, two positive → neutral, and one negative → neutral. Several comments quoted Tom's **“Kitten shopping!”** line or other dialogue that sounded emotional when removed from its fictional context.

The one negative-labeled comment expressed disappointment about **another episode**, raising a distinction between the comment's expressed sentiment and the *target* of that sentiment. This limitation is documented rather than treated as reliable evidence of video-specific dissatisfaction.

### Next Friday: first cross-series evaluation

The pilot provided a new community for testing the unchanged classifier. The first-pass evaluation recorded **67/94 correct (71.28% accuracy)** and approximately **0.763 neutral/positive macro-F1**. After reviewing ambiguous annotations and changing two neutral labels to positive, the post-review results were **69/94 correct (73.40%)** and approximately **0.790 neutral/positive macro-F1**.

First-pass annotations and results were preserved. **The post-review improvement reflects changed human reference labels, not improved model predictions**, and the post-review figures should not be presented as an independent performance gain.

Recurring errors included excited **Hatsune Miku references**, comparisons to other cartoons, and emotionally worded observations. Additional missed positive comments were written in **Spanish, Portuguese, and Arabic**, suggesting that multilingual evaluation deserves more attention. These examples identify possible weaknesses; they do not establish language-level error rates or causal mechanisms.

### Interpretation and next steps

These are small, nonrandom, episode-level samples with differing class distributions. Comparing raw accuracy between them is not proof of superior generalization. The pilot is useful preliminary evidence of **cross-series transfer**, not evidence that V3 would work equally well for arbitrary YouTube creators.

Future expansion should prioritize additional series, fresh annotations made before seeing predictions, clearer sentiment-target conventions, multilingual evaluation, and eventually an independently held-out test set. The academic release is unchanged.

## 11. Interactive React Dashboard

The React dashboard presents the results of the sentiment analysis.

Its features include:

- Episode-based sentiment visualizations
- Manual annotation distributions
- Model-predicted sentiment distributions
- Cross-episode comparisons
- Model V3 accuracy by episode
- V3 versus V4 performance comparison
- Explanations of the machine-learning methodology
- Research findings and limitations
- Responsive interface design

The dashboard primarily displays V3 predictions, while V4 is presented as an experimental comparison.

The dashboard uses generated summary data and does not require retraining the models whenever it is opened.

## 12. Project Structure

The project is organized into Python research scripts, datasets, evaluation results, and the React dashboard.

```text
eddsworld-sentiment-starter/
|
|-- README.md
|-- .gitignore
|-- requirements.txt
|
|-- data/
|   |-- dashboard/
|   |-- next_friday/              # separate cross-series pilot data (local)
|   |-- annotation_backups/       (local)
|   |-- *_comments.csv            (local)
|   |-- *_evaluation*.csv         (local)
|   |-- *_predictions*.csv        (local)
|
|-- models/                       (local model files)
|
|-- results/
|   |-- error_analysis/
|   |-- v4/
|   |-- spares/                    # optional summary of seventh episode
|   |-- cross_series/next_friday/  # separate pilot reports
|
|-- eddsworld-dashboard/
|   |-- public/
|   |   |-- data/
|   |-- src/
|   |   |-- components/
|   |-- package.json
|
|-- collect_comments.py
|-- predict_comments.py
|-- analyze_model_errors.py
|-- evaluate_v3_metrics.py
|-- build_master_dataset.py
|-- train_model_v4.py
```

Some local datasets and trained model artifacts are excluded from the Git repository because of file-size, privacy, and redistribution considerations.

Additional development scripts may be present beyond those shown in this overview.

## 13. Local Setup

### 13.1 Python Environment

Clone the repository and open PowerShell in its main directory.

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

The Python scripts assume that their required input files are available in the expected directories.

The external training dataset is expected at:

```text
data/youtube-comments-sentiment.csv
```

Its required columns include:

```text
CommentText
Sentiment
```

### 13.2 Generate Evaluation Results

If the original audited evaluation CSVs and V3 prediction files are available, the existing results can be regenerated using:

```powershell
python analyze_model_errors.py
python evaluate_v3_metrics.py
python build_master_dataset.py
```

These scripts should be run from the main project directory.

**Important:** Some analysis scripts overwrite generated outputs. Preserve manually edited notes or previous results before rerunning them.

### 13.3 Update the Dashboard JSON

After regenerating the episode summary:

```powershell
Copy-Item "data/dashboard/eddsworld_episode_summary.json" "eddsworld-dashboard/public/data/eddsworld_episode_summary.json" -Force
```

This synchronizes the dashboard with the latest generated results.

### 13.4 Run the React Dashboard

Navigate into the React project:

```powershell
cd eddsworld-dashboard
```

Install dependencies:

```powershell
npm install
```

Start the development server:

```powershell
npm run dev
```

Open the local address displayed by Vite, commonly:

```text
http://localhost:5173/
```

### 13.5 Production Build

From the React project directory:

```powershell
npm run build
npm run preview
```

The preview allows the production build to be tested locally.

## 14. Optional V4 Retraining

The experimental V4 model can be trained using:

```powershell
python train_model_v4.py --input "data/youtube-comments-sentiment.csv" --sample-size 15000
```

Run this command from the main Python project directory.

The script saves the trained model to:

```text
models/sentiment_model_v4.joblib
```

It also generates experimental comparison files under:

```text
results/v4/
```

The comparison requires the corresponding V3 review data.

**V4 does not replace the V3 predictions used by the dashboard.**

## 15. Reproducibility

The repository provides source code, methodology documentation, and selected generated research outputs.

However, it may not contain every file required for full experimental reproduction.

Some raw comments, manually annotated datasets, external training data, and trained model files are retained locally rather than redistributed.

Consequently:

- The included dashboard data can support viewing published visualizations.
- Repeating the machine-learning experiments requires the original input datasets.
- Regenerating predictions requires the corresponding trained models or retraining procedures.
- Reproducing exact experimental comparisons requires the appropriate data splits, dependencies, and model configurations.

For stronger reproducibility, future releases should document exact dependency versions, random seeds, and dataset provenance.

## 16. Limitations and Responsible Use

The study has several limitations.

**Limited episode coverage:** The academic release contains six Eddsworld episodes; the subsequent expansion evaluates *Spares* and one pilot from a different series. These samples remain small.

**Sampling limitations:** YouTube comments are not a random or representative sample of all viewers.

**Class imbalance:** The manually evaluated comments were predominantly neutral.

**Missing negative examples:** The academic Eddsworld benchmark and the Next Friday pilot contain no human-negative examples. The separate Spares cohort contains only one, which is inadequate for reliable negative-class evaluation.

**Exploratory evaluation:** The same Eddsworld samples were examined during annotation review and model development. They cannot serve as an independent final test of generalization.

**Domain mismatch:** The external training dataset may differ from Eddsworld fandom discussions in vocabulary, language conventions, and labeling criteria.

**Contextual ambiguity:** Some comments require familiarity with episode events, characters, or fandom references.

Model predictions should not be interpreted as verified statements of audience opinion.

The project also aims to avoid unnecessary publication of personal information, API credentials, and raw third-party datasets. Redistribution of data and trained artifacts should be reviewed against applicable licenses and YouTube API policies.

## 17. Conclusion

The completed academic release investigated how traditional machine-learning classifiers perform when analyzing sentiment in informal Eddsworld YouTube discussions.

Across the model development process, word-level features, character-level features, class weighting, combined feature representations, and a two-stage classification architecture were explored.

V3 achieved stronger results than V4 on the revised six-episode exploratory evaluation and was retained as the primary dashboard model.

The results suggest that model architecture alone does not resolve the challenges of context-dependent fandom language.

In particular, descriptive references, nostalgia, slang, and quotations can be difficult to distinguish from explicit sentiment.

The experiments also demonstrate the importance of careful annotation, error analysis, class-specific evaluation metrics, and acknowledging dataset limitations.

The completed academic project provides a foundation for further research into domain-specific sentiment analysis. Since the presentation, an unchanged V3 model has also been evaluated on *Spares* and the separate *Next Friday* pilot, with original and post-review results preserved.

## 18. Future Development

Potential extensions include:

- Domain-adapted sentiment classification
- Larger and more diverse labeled datasets
- Independent test samples containing negative comments
- Comparisons with established sentiment analysis models
- Further Eddsworld episodes beyond the seventh analyzed episode
- Improved handling of fandom-specific expressions
- Interactive comment classification
- Expanded visualizations and public demonstrations

These are proposed future directions rather than features claimed in the current academic release.

A more advanced version may eventually be developed for a technology exhibition such as DigiTec.

---

**Project status:** Academic version completed — December 2026; research expansion ongoing.

**Primary model:** V3 — Combined word and character TF-IDF with balanced Logistic Regression.

**Research focus:** Machine-learning sentiment classification and error analysis in Eddsworld YouTube comments, with a separate cross-series transfer evaluation.
