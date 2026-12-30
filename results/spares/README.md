# Spares — V3 Evaluation

**Episode:** Spares (Eddsworld Classic)  
**Model:** Frozen V3 — combined word and character TF-IDF with balanced Logistic Regression

## Dataset

- Collected comments: 200
- Manually annotated: 100
- Evaluable: 85
- Neutral: 71
- Positive: 13
- Negative: 1
- Unclear: 15

## Evaluation Results

| Metric               |  Value |
| -------------------- | -----: |
| Accuracy             | 75.29% |
| Correct predictions  |  64/85 |
| Neutral F1           |  0.835 |
| Positive F1          |  0.759 |
| Negative F1          |  0.000 |
| Three-class macro-F1 |  0.531 |

## Main Findings

The model correctly classified 11 of the 13 positive comments but misclassified 18 of the 71 neutral comments.

Several errors involved recognizable episode quotations, fictional violence, emotional expressions, and fandom references.

The model did not correctly classify the single human-negative comment. Because this example expressed disappointment with another episode, its sentiment target should be considered when interpreting the result.

## Limitations

This is a small, newly annotated episode-level evaluation. One negative example is insufficient to assess negative-class generalization.

The original human annotations were preserved separately from error analysis. The model was not retrained for this evaluation.
