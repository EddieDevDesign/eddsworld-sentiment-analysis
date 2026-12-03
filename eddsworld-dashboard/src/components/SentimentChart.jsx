import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

const COLORS = {
  Positive: "#40b98a",
  Neutral: "#8b95a7",
  Negative: "#e76e73",
  Unclear: "#d8a35d",
};

function SentimentChart({ episode, type = "human" }) {
  const isHuman = type === "human";

  const data = isHuman
    ? [
        { name: "Positive", value: episode.human_positive },
        { name: "Neutral", value: episode.human_neutral },
        { name: "Negative", value: episode.human_negative },
        { name: "Unclear", value: episode.human_unclear },
      ]
    : [
        { name: "Positive", value: episode.predicted_positive },
        { name: "Neutral", value: episode.predicted_neutral },
        { name: "Negative", value: episode.predicted_negative },
      ];

  const sampleSize = isHuman
    ? episode.human_reviewed
    : episode.comments_collected;

  return (
    <div className="chart-card">
      <h3>
        {isHuman
          ? "Human-annotated sentiment"
          : "Machine-predicted sentiment (V3)"}
      </h3>

      <p className="chart-description">
        {isHuman
          ? `Based on ${sampleSize} manually reviewed comments`
          : `Based on ${sampleSize} comments classified by V3`}
      </p>

      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              innerRadius={65}
              outerRadius={100}
              paddingAngle={2}
            >
              {data.map((entry) => (
                <Cell key={entry.name} fill={COLORS[entry.name]} />
              ))}
            </Pie>

            <Tooltip
              formatter={(value, name) => [
                `${value} comments (${((value / sampleSize) * 100).toFixed(
                  1,
                )}%)`,
                name,
              ]}
            />

            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <p className="chart-note">
        {isHuman
          ? 'Includes comments marked "unclear", which were excluded from model evaluation.'
          : "These are unverified model predictions, not confirmed audience opinions."}
      </p>
    </div>
  );
}

export default SentimentChart;
