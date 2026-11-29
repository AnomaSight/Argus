import { useEffect, useState } from "react";

import { getResults } from "../api/client";
import type { ResultTable } from "../api/types";
import ResultsTable from "../components/ResultsTable";

export default function ResultsPage() {
  const [tables, setTables] = useState<ResultTable[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getResults()
      .then(setTables)
      .catch((e: Error) => setError(e.message));
  }, []);

  // Each summary table carries its per-seed table (report.py's *_seeds.csv) folded underneath.
  const names = new Set(tables?.map((t) => t.name));
  const seedsOf = (name: string) => tables?.find((t) => t.name === `${name}_seeds`);
  const main = tables?.filter((t) => !(t.name.endsWith("_seeds") && names.has(t.name.slice(0, -6))));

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
