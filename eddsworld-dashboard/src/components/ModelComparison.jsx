import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

const modelMetrics = [
  {
    metric: "Accuracy",
    V3: 72.93,
    V4: 71.69,
  },
  {
    metric: "Positive Precision",
    V3: 45.0,
    V4: 42.6,
  },
  {
    metric: "Positive Recall",
    V3: 68.5,
    V4: 58.9,
  },
  {
    metric: "Macro-F1",
    V3: 68.34,
    V4: 65.79,
  },
];

function ModelComparison() {
  return (
    <section className="model-comparison" id="model-comparison">
      <h2>V3 vs. V4: Model Comparison</h2>

      <p>
        Comparing two machine learning approaches on 484 manually evaluated
        Eddsworld comments.
      </p>

      <div className="model-comparison-panel">
        <div className="model-comparison-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={modelMetrics}>
              <CartesianGrid
                stroke="#444"
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="metric"
                stroke="#bbb"
                interval={0}
                tick={{ fontSize: 11 }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#bbb"
                tickFormatter={(value) => `${value}%`}
              />

              <Tooltip
                formatter={(value, name) => [`${value.toFixed(2)}%`, name]}
                contentStyle={{
                  backgroundColor: "#202820",
                  border: "1px solid #526852",
                }}
              />

              <Legend />

              <Bar
                dataKey="V3"
                fill="#80db76"
                maxBarSize={65}
                isAnimationActive={false}
              />

              <Bar
                dataKey="V4"
                fill="#80a6db"
                maxBarSize={65}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="model-conclusion">
          <h3>Research Finding</h3>

          <p>
            V3 combines word-level and character-level TF-IDF features with
            balanced Logistic Regression.
          </p>

          <p>
            V4 uses a two-stage classification approach: neutral versus
            evaluative, followed by positive versus negative.
          </p>

          <p>
            Although V4 reduced some neutral-to-positive errors, it also missed
            more genuinely positive comments.
          </p>

          <p>
            V3 achieved a higher supported-class macro-F1 score (0.6834 versus
            0.6579), so it remains the selected dashboard model.
          </p>
        </div>
      </div>

      <p className="comparison-note">
        Results are exploratory and based on an audited evaluation dataset
        already examined during model development. The Eddsworld sample contains
        no human-labeled negative examples, so these metrics do not establish
        negative-class performance.
      </p>
    </section>
  );
}

export default ModelComparison;
