const modelVersions = [
  {
    name: "V1",
    title: "Word-level baseline",
    features: "Word TF-IDF (unigrams + bigrams)",
    classifier: "Balanced Logistic Regression",
    accuracy: 61.8,
    fandomAccuracy: 65.1,
    fandomLabel: "Historical WTFuture accuracy",
    description:
      "Our initial baseline used individual words and pairs of consecutive words to classify sentiment.",
  },
  {
    name: "V2",
    title: "Character-based features",
    features: "Character TF-IDF (3–5 character n-grams)",
    classifier: "Logistic Regression",
    accuracy: 62.6,
    fandomAccuracy: 68.3,
    fandomLabel: "Historical WTFuture accuracy",
    description:
      "Character-level patterns were introduced to better represent spelling variations, slang, and informal language.",
  },
  {
    name: "V2 Balanced",
    title: "Class weighting",
    features: "Character TF-IDF (3–5 character n-grams)",
    classifier: "Balanced Logistic Regression",
    accuracy: 62.5,
    fandomAccuracy: 71.4,
    fandomLabel: "Historical WTFuture accuracy",
    description:
      "We retained character-level features while adjusting class weights to give less frequent sentiment classes greater influence.",
  },
  {
    name: "V3",
    title: "Combined features",
    features: "Word + character TF-IDF",
    classifier: "Balanced Logistic Regression",
    accuracy: 63.5,
    fandomAccuracy: 72.93,
    fandomLabel: "Six-episode accuracy (post-audit)",
    description:
      "Word and character features were combined to capture both vocabulary and spelling patterns. V3 remains the selected dashboard model.",
  },
  {
    name: "V4",
    title: "Two-stage classification",
    features: "TF-IDF word + character features",
    classifier: "Two-stage Logistic Regression",
    accuracy: 61.33,
    fandomAccuracy: 71.69,
    fandomLabel: "Six-episode accuracy (post-audit)",
    description:
      "An experimental architecture first separates neutral from evaluative comments, then classifies evaluative comments as positive or negative.",
  },
];

function AboutExperiment() {
  return (
    <section className="about-experiment" id="about-experiment">
      <div className="about-heading">
        <span className="section-label">BEHIND THE EXPERIMENT</span>

        <h2>How Does the Sentiment Model Work?</h2>

        <p>
          Exploring how machine learning interprets sentiment in Eddsworld
          YouTube comments, from initial baselines to experimental model
          architectures.
        </p>
      </div>

      {/* 01 - DATA COLLECTION */}

      <div className="about-panel">
        <h3>01 / Data Collection and Preparation</h3>

        <p>
          We used the YouTube Data API to collect 200 top-level comments from
          each of six Eddsworld episodes, covering the Classic, Legacy, and
          Beyond production eras. Each era is represented by two episodes.
        </p>

        <p>
          For model training, we used a separate, labeled YouTube comment
          dataset. After preparation, 15,000 examples were sampled, with 12,000
          used for training and 3,000 held out for external testing.
        </p>

        <p>
          We manually annotated 100 comments per Eddsworld episode using four
          labels: positive, neutral, negative, and unclear. The annotations were
          subsequently reviewed for consistency.
        </p>

        <div className="about-mini-stats">
          <div>
            <strong>1,200</strong>
            <span>Collected comments</span>
          </div>

          <div>
            <strong>600</strong>
            <span>Manually reviewed</span>
          </div>

          <div>
            <strong>484</strong>
            <span>Evaluable labels</span>
          </div>
        </div>
      </div>

      {/* 02 + 03 - CORE CONCEPTS */}

      <div className="about-concepts">
        <article className="about-panel">
          <h3>02 / What Is TF-IDF?</h3>

          <p>TF-IDF stands for Term Frequency–Inverse Document Frequency.</p>

          <p>
            It transforms text into numerical features, giving greater
            importance to terms that help distinguish documents from one
            another.
          </p>

          <p>
            Our experiments compared word-level features, character-level
            patterns, and combinations of both.
          </p>

          <div className="about-example">
            <span>Example comment</span>

            <code>"This episode is amazing!"</code>

            <span>
              TF-IDF represents the words or character patterns as numerical
              features that a classifier can process.
            </span>
          </div>
        </article>

        <article className="about-panel">
          <h3>03 / What Is Logistic Regression?</h3>

          <p>
            Logistic Regression is a classification algorithm that learns
            relationships between numerical features and sentiment labels.
          </p>

          <p>
            V1 through V3 used multiclass classification to predict negative,
            neutral, or positive sentiment directly.
          </p>

          <p>
            V4 tested a two-stage approach: first distinguishing neutral from
            evaluative comments, then determining positive or negative polarity.
          </p>

          <div className="about-example">
            <span>V3 workflow</span>

            <code>Comment → TF-IDF → Logistic Regression → Sentiment</code>

            <span>V4 workflow</span>

            <code>Comment → Neutral/Evaluative → Polarity (if evaluative)</code>
          </div>
        </article>
      </div>

      {/* 04 - MODEL DEVELOPMENT */}

      <div className="about-panel">
        <h3>04 / Model Development</h3>

        <p>
          We tested five model configurations across four main version numbers,
          investigating text representation, class weighting, and classification
          architecture.
        </p>

        <p>
          V3 was selected as the main dashboard model. V4 was developed to
          investigate whether separating evaluative-language detection from
          sentiment polarity could reduce classification errors.
        </p>

        <div className="model-grid">
          {modelVersions.map((model) => (
            <article
              key={model.name}
              className={`model-card ${
                model.name === "V3" ? "model-final" : ""
              }`}
            >
              <span className="model-version">{model.name}</span>

              <h4>{model.title}</h4>

              <p>{model.description}</p>

              <div className="model-detail">
                <strong>Features</strong>
                <span>{model.features}</span>
              </div>

              <div className="model-detail">
                <strong>Classifier</strong>
                <span>{model.classifier}</span>
              </div>

              <div className="model-score">
                <div>
                  <strong>{model.accuracy}%</strong>
                  <span>External test accuracy</span>
                </div>

                <div>
                  <strong>{model.fandomAccuracy}%</strong>
                  <span>{model.fandomLabel}</span>
                </div>
              </div>
            </article>
          ))}
        </div>

        <p className="about-footnote">
          External test accuracy was measured on 3,000 held-out general YouTube
          comments. Historical V1, V2, and V2 Balanced WTFuture results used the
          original 63-comment evaluation before annotation revisions. V3 and V4
          fandom accuracy uses the revised six-episode evaluation containing 484
          evaluable comments. These fandom scores are not all directly
          comparable.
        </p>
      </div>

      {/* 05 - EVALUATION */}

      <div className="about-panel">
        <h3>05 / Evaluation and Limitations</h3>

        <p>
          Model performance was evaluated using accuracy, precision, recall,
          F1-score, and confusion matrices.
        </p>

        <div className="evaluation-grid">
          <div>
            <h4>Accuracy</h4>
            <p>
              The proportion of predictions that match the human-provided
              labels.
            </p>
          </div>

          <div>
            <h4>Precision</h4>
            <p>
              Of the comments predicted as a particular sentiment, how many were
              correctly classified?
            </p>
          </div>

          <div>
            <h4>Recall</h4>
            <p>
              Of the comments that actually belong to a sentiment class, how
              many did the model identify?
            </p>
          </div>

          <div>
            <h4>F1-score</h4>
            <p>
              The harmonic mean of precision and recall. Macro-F1 averages
              results across the evaluated classes.
            </p>
          </div>
        </div>

        <p>
          Following annotation review, 484 of the 600 manually examined comments
          were evaluable. The remaining 116 were labeled unclear and excluded
          from sentiment classification metrics.
        </p>

        <p>
          Among the evaluable comments, 411 were neutral and 73 were positive.
          None received a human negative label. Consequently, negative-class
          recall and F1-score cannot be reliably evaluated using these fandom
          samples.
        </p>

        <p>
          V3 achieved 72.93% accuracy and a supported-class macro-F1 of 0.6834.
          V4 achieved 71.69% accuracy and a macro-F1 of 0.6579 on the same
          revised evaluation set.
        </p>

        <p>
          An always-neutral classifier would achieve approximately 84.9%
          accuracy on this imbalanced sample. Therefore, accuracy alone is not
          sufficient to judge model quality. Class-specific metrics are
          essential.
        </p>

        <p>
          The Eddsworld results are exploratory. Annotation decisions and model
          errors were inspected during development, so this is not an untouched
          independent test set. Model predictions are not verified statements of
          audience opinion.
        </p>
      </div>

      {/* 06 - ERROR ANALYSIS */}

      <div className="about-panel">
        <h3>06 / Error Analysis and Findings</h3>

        <p>
          We investigated cases where model predictions disagreed with manually
          assigned labels. Several recurring challenges emerged from the
          analysis.
        </p>

        <div className="evaluation-grid">
          <div>
            <h4>Fandom References</h4>
            <p>
              Character names, quotations, and recognizable jokes can be
              mistaken for sentiment even when used descriptively.
            </p>
          </div>

          <div>
            <h4>Slang and Informal Language</h4>
            <p>
              Internet expressions and unusual spelling can be difficult to
              interpret without context.
            </p>
          </div>

          <div>
            <h4>Emotional Context</h4>
            <p>
              Nostalgia, grief, and reactions to fictional events do not always
              indicate positive or negative evaluation of an episode.
            </p>
          </div>

          <div>
            <h4>Neutral-Class Ambiguity</h4>
            <p>
              Observations and references are sometimes classified as
              evaluations, contributing to false positive and false negative
              sentiment.
            </p>
          </div>
        </div>

        <p>
          Controlled experiments with emoticons, fandom references, and slang
          illustrated how changes in wording could affect V3 predictions. These
          tests helped identify sensitivities, but were not a substitute for
          labeled evaluation data.
        </p>

        <p>
          A consistency audit of the human labels also revealed cases where
          explicit praise had been recorded as neutral, or understandable
          references had been marked unclear. Original annotations were
          preserved for comparison.
        </p>

        <p>
          V4 reduced certain neutral-to-positive errors but also missed more
          genuinely positive comments. This contributed to its lower positive
          recall and supported-class macro-F1 compared with V3.
        </p>
      </div>

      {/* 07 - CONCLUSION */}

      <div className="about-panel">
        <h3>07 / Conclusion and Future Development</h3>

        <p>
          The experiments demonstrate that different feature representations and
          classification architectures affect how sentiment is identified in
          informal online discussions.
        </p>

        <p>
          V3 achieved the strongest overall results among the two models
          evaluated on the revised six-episode benchmark, while V4 demonstrated
          that a more complex classification pipeline does not automatically
          improve performance.
        </p>

        <p>
          The results also suggest that the differences between general YouTube
          training data and fandom-specific language are an important challenge.
        </p>

        <p>
          Future work could investigate domain-adapted training, independent
          evaluation datasets, additional sentiment models, and expanded
          coverage of Eddsworld episodes.
        </p>

        <p>
          The current project represents a completed academic experiment and
          provides a foundation for further research and potential public
          demonstrations.
        </p>
      </div>
    </section>
  );
}

export default AboutExperiment;
