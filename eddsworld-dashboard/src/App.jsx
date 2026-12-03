import { useEffect, useState } from "react";
import SentimentChart from "./components/SentimentChart";
import EraComparison from "./components/EraComparison";
import AboutExperiment from "./components/AboutExperiment";
import Navbar from "./components/Navbar";
import ModelComparison from "./components/ModelComparison";
import "./App.css";

const episodeArtwork = {
  wtfuture: {
    image: "https://i.ytimg.com/vi/xwLNu5MHXFs/hqdefault.jpg",
    year: "2010",
  },
  the_end_part2: {
    image: "https://i.ytimg.com/vi/PxtRL1tclds/hqdefault.jpg",
    year: "2016",
  },
  the_beaster_bunny: {
    image: "https://i.ytimg.com/vi/IN9AUtvhvdM/hqdefault.jpg",
    year: "2021",
  },

  hammer_and_fail_part1: {
    image: "https://i.ytimg.com/vi/j-iJUbN0hzM/hqdefault.jpg",
    year: "2010",
  },
  fun_dead: {
    image: "https://i.ytimg.com/vi/3w1pFW44xkM/hqdefault.jpg",
    year: "2014",
  },
  surf_and_turf_wars_part1: {
    image: "https://i.ytimg.com/vi/V721mZcriMY/hqdefault.jpg",
    year: "2022",
  },
};

function App() {
  const [episodes, setEpisodes] = useState([]);
  const [selectedEpisode, setSelectedEpisode] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/data/eddsworld_episode_summary.json")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Failed to load episode data");
        }
        return response.json();
      })
      .then((data) => {
        setEpisodes(data);
        setSelectedEpisode(data[0] ?? null);
      })
      .catch((err) => setError(err.message));
  }, []);

  return (
    <>
      <Navbar />
      <main className="dashboard">
        <header>
          <h1>Eddsworld Sentiment Explorer</h1>
          <p>Exploring fan reactions through machine learning</p>
        </header>

        {error && <p role="alert">{error}</p>}

        <section id="episodes">
          <h2>Select an Episode</h2>

          <div className="episode-grid">
            {episodes.map((episode) => {
              const artwork = episodeArtwork[episode.episode_id];

              return (
                <button
                  key={episode.episode_id}
                  type="button"
                  className={`episode-card ${
                    selectedEpisode?.episode_id === episode.episode_id
                      ? "selected"
                      : ""
                  }`}
                  aria-pressed={
                    selectedEpisode?.episode_id === episode.episode_id
                  }
                  onClick={() => setSelectedEpisode(episode)}
                >
                  <div className="episode-image">
                    {artwork && (
                      <img
                        src={artwork.image}
                        alt={`${episode.episode_title} thumbnail`}
                      />
                    )}

                    <span className="era-badge">{episode.era} Era</span>
                  </div>

                  <div className="episode-info">
                    <h3>{episode.episode_title}</h3>

                    <div className="episode-meta">
                      <span>{artwork?.year ?? "Eddsworld"}</span>
                      <span>{episode.comments_collected} comments</span>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {selectedEpisode && (
          <section className="analysis">
            <h2>{selectedEpisode.episode_title}</h2>
            <p>{selectedEpisode.era} Era · Sentiment Analysis</p>

            <div className="stats-grid">
              <div className="stat-card">
                <h3>{selectedEpisode.comments_collected}</h3>
                <p>Collected Comments</p>
              </div>

              <div className="stat-card">
                <h3>{selectedEpisode.human_reviewed}</h3>
                <p>Human Reviewed</p>
              </div>

              <div className="stat-card">
                <h3>{selectedEpisode.human_unclear}</h3>
                <p>Unclear Comments</p>
              </div>

              <div className="stat-card">
                <h3>
                  {(
                    selectedEpisode.model_v3_accuracy_on_evaluable * 100
                  ).toFixed(1)}
                  %
                </h3>
                <p>V3 Accuracy on Evaluable Comments</p>
              </div>
            </div>

            <h3>Human Annotation Results</h3>

            <div className="charts-grid">
              <SentimentChart episode={selectedEpisode} type="human" />

              <SentimentChart episode={selectedEpisode} type="model" />
            </div>

            <small>
              Model accuracy is measured only on manually reviewed, evaluable
              comments. It does not represent audience approval.
            </small>
          </section>
        )}
        <EraComparison episodes={episodes} />
        <ModelComparison />
        <AboutExperiment />
      </main>
    </>
  );
}

export default App;
