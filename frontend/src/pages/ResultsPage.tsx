import { useEffect, useState } from "react";

import { getResults } from "../api/client";
import type { ResultTable } from "../api/types";
import ResultsTable from "../components/ResultsTable";

// One group of tables at a time: with both datasets, stress, review zone and the checks there
// are dozens of tables, too many to scroll through.
const TOPICS = ["Memory sweep", "Stress tests", "Review zone", "Spatial lift", "Real-world photos", "Other"] as const;
type Topic = (typeof TOPICS)[number];
function topicOf(name: string): Topic {
  if (name.startsWith("stress/")) return "Stress tests";
  if (name.startsWith("review_zone/")) return "Review zone";
  if (name.startsWith("real_world/")) return "Real-world photos";
  if (name.includes("spatial_lift")) return "Spatial lift";
  if (name.includes("memory_sweep")) return "Memory sweep";
  return "Other";
}

export default function ResultsPage() {
  const [tables, setTables] = useState<ResultTable[] | null>(null);
  const [error, setError] = useState("");
  const [topic, setTopic] = useState<Topic>("Memory sweep");

  useEffect(() => {
    getResults()
      .then(setTables)
      .catch((e: Error) => setError(e.message));
  }, []);

  // Each summary table carries its per-seed table (report.py's *_seeds.csv) folded underneath.
  const names = new Set(tables?.map((t) => t.name));
  const seedsOf = (name: string) => tables?.find((t) => t.name === `${name}_seeds`);
  const all = tables?.filter((t) => !(t.name.endsWith("_seeds") && names.has(t.name.slice(0, -6))));
  const present = TOPICS.filter((x) => all?.some((t) => topicOf(t.name) === x));
  const shown = present.includes(topic) ? topic : present[0];
  const main = all?.filter((t) => topicOf(t.name) === shown);

  return (
    <main className="page">
      <header className="page-head">
        <h1>Results</h1>
        <p>
          False-positive rate, recall and AUROC for each memory setting, at the calibrated threshold. Each cell is
          the mean over seeds, with the range across seeds and the 95% interval underneath.
        </p>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      {present.length > 1 && (
        <div className="toggle topics" role="group" aria-label="Which results to show">
          {present.map((x) => (
            <button key={x} type="button" aria-pressed={shown === x} onClick={() => setTopic(x)}>
              {x}
            </button>
          ))}
        </div>
      )}
      {tables?.length === 0 && (
        <p className="empty">No result tables yet. They appear here once argus report writes them to artifacts/results/.</p>
      )}
      {main?.map((t) => {
        const seeds = seedsOf(t.name);
        return (
          <div key={t.name}>
            <ResultsTable table={t} />
            {seeds && (
              <details className="per-seed">
                <summary>Each seed</summary>
                <ResultsTable table={seeds} heading={false} />
              </details>
            )}
          </div>
        );
      })}
      {main?.length ? (
        <p className="fine key">
          <span className="over">FPR above the target</span>
          <span className="breaks">above it even at the interval's lower end</span>
        </p>
      ) : null}
    </main>
  );
}
