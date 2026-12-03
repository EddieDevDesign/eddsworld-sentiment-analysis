import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LabelList,
} from "recharts";

const COLORS = {
  positive: "#40b98a",
  neutral: "#8b95a7",
  negative: "#e76e73",
  unclear: "#d8a35d",
  accuracy: "#80db76",
};

function EraComparison({ episodes }) {
  if (episodes.length === 0) return null;

  const comparisonData = episodes.map((episode) => ({
    era: episode.era,
    title: episode.episode_title,
    positive: episode.positive,
    neutral: episode.neutral,
    negative: episode.negative,
    unclear: episode.unclear,
    reviewed: episode.reviewed,
    accuracy: episode.model_v3_accuracy_on_evaluable * 100,
    chartLabel:
      {
        wtfuture: "WTFuture",
        hammer_and_fail_part1: "Hammer & Fail",
        the_end_part2: "The End Pt. 2",
        fun_dead: "Fun Dead",
        the_beaster_bunny: "Beaster Bunny",
        surf_and_turf_wars_part1: "Surf & Turf Pt. 1",
      }[episode.episode_id] ?? episode.episode_title,
  }));
  console.table(comparisonData);

  // Convert human counts into percentages.
  const sentimentData = comparisonData.map((episode) => ({
    ...episode,
    positive: (episode.positive / episode.reviewed) * 100,
    neutral: (episode.neutral / episode.reviewed) * 100,
    negative: (episode.negative / episode.reviewed) * 100,
    unclear: (episode.unclear / episode.reviewed) * 100,
  }));

  return (
    <section className="era-comparison" id="compare-eras">
      <h2>Compare Eddsworld Eras</h2>
      <p className="comparison-note">
        Each production era is represented by two sampled episodes. These
        results describe the selected samples and are not representative of all
        Eddsworld viewers or entire production eras. No manually reviewed
        comments were labeled negative.
      </p>

      <div className="comparison-chart">
        <h3>Human Sentiment Distribution</h3>
        <p>
          Percentage of 100 manually reviewed comments per episode, including
          unclear comments.
        </p>

        <div className="comparison-chart-area">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sentimentData}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#444"
                vertical={false}
              />

              <XAxis
                dataKey="chartLabel"
                stroke="#bbb"
                interval={0}
                angle={-25}
                textAnchor="end"
                height={85}
                tick={{ fontSize: 12 }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#bbb"
                tickFormatter={(value) => `${value}%`}
              />

              <Tooltip
                formatter={(value, name) => [`${value.toFixed(1)}%`, name]}
                contentStyle={{
                  backgroundColor: "#202820",
                  border: "1px solid #526852",
                  color: "#fff",
                }}
                labelFormatter={(label, payload) => {
                  const episode = payload?.[0]?.payload;
                  return episode ? `${episode.title} (${episode.era})` : label;
                }}
              />

              <Legend />

              <Bar
                dataKey="accuracy"
                name="V3 Accuracy"
                fill="#80db76"
                opacity={1}
                isAnimationActive={false}
                maxBarSize={110}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="comparison-chart">
        <h3>Model V3 Accuracy by Episode</h3>
        <p>
          Accuracy on human-labeled, evaluable comments. Unclear comments are
          excluded.
        </p>

        <div className="comparison-chart-area">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonData}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#444"
                vertical={false}
              />

              <XAxis
                dataKey="title"
                stroke="#bbb"
                interval={0}
                angle={-25}
                textAnchor="end"
                height={100}
                tick={{ fontSize: 11 }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#bbb"
                tickFormatter={(value) => `${value}%`}
              />

              <Tooltip
                formatter={(value) => [`${value.toFixed(1)}%`, "V3 Accuracy"]}
                contentStyle={{
                  backgroundColor: "#202820",
                  border: "1px solid #526852",
                  color: "#fff",
                }}
                labelFormatter={(label, payload) => {
                  const episode = payload?.[0]?.payload;
                  return episode ? `${episode.title} (${episode.era})` : label;
                }}
              />

              <Bar
                dataKey="accuracy"
                name="V3 Accuracy"
                fill={COLORS.accuracy}
                radius={[6, 6, 0, 0]}
                maxBarSize={110}
              >
                <LabelList
                  dataKey="accuracy"
                  position="top"
                  formatter={(value) => `${value.toFixed(1)}%`}
                  fill="#fff"
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <p className="comparison-note">
          Evaluable sample sizes:
          {episodes.map((episode) => (
            <span key={episode.episode_id}>
              {" "}
              {episode.episode_title} ({episode.human_evaluable});
            </span>
          ))}{" "}
          Accuracy describes agreement with human labels, not audience approval.
        </p>
      </div>

      <p className="comparison-note">
        Each era is represented by one episode. The samples are not
        representative of all Eddsworld viewers or entire production eras. No
        manually reviewed comments were labeled negative.
      </p>
    </section>
  );
}

export default EraComparison;
