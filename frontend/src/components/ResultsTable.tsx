import { useState } from "react";

import type { Cell, ResultTable } from "../api/types";

// report.py (P2.2) writes a metric as `x` plus optional `x_min`, `x_max`, `x_ci_low`,
// `x_ci_high`. Those fold into x's cell, so a 24-column CSV reads as 10 columns.
const SUFFIXES = ["_min", "_max", "_ci_low", "_ci_high"];

const LABELS: Record<string, string> = {
  setting: "Setting",
  seed: "Seed",
  seeds: "Seeds",
  tau: "τ",
  fpr: "FPR",
  recall: "Recall",
  image_auroc: "Image AUROC",
  pixel_auroc: "Pixel AUROC",
  pro: "PRO",
  bank_mb: "Bank MB",
  ms_per_image: "ms / image",
  setup_s: "Setup s",
  perturbation: "Perturbation",
  severity: "Severity",
  recall_point: "Point recall",
  n_point: "Point defects",
  flagged_point: "Points flagged",
  paired: "Paired hit rate",
  crossed: "Crossed hit rate",
  lift: "Lift",
  p_value: "p (permutation)",
  exceeds_at: "Exceeds at",
  clearly_breaks_at: "Clearly breaks at",
  max_severity: "Max severity",
  fpr_at_max: "FPR at max",
};

const DATASETS: Record<string, string> = { mvtec_ad: "MVTec AD", isp_ad: "ISP-AD" };

// Decimals per column; rates, AUROC and tau default to 3.
const DECIMALS: Record<string, number> = {
  seed: 0,
  seeds: 0,
  severity: 0,
  exceeds_at: 0,
  clearly_breaks_at: 0,
  max_severity: 0,
  n: 0,
  n_point: 0,
  flagged_point: 0,
  bank_mb: 2,
  ms_per_image: 1,
  setup_s: 1,
};

const fmt = (c: Cell, col = "") =>
  c === null ? "–" : typeof c === "string" ? c : c.toFixed(DECIMALS[col] ?? 3);

/** "mvtec_ad/hazelnut/memory_sweep_alpha0.05" or "stress/mvtec_ad/hazelnut/stress_alpha0.05_breaks"
 * -> title, subtitle, FPR target. */
export function describe(name: string) {
  const m = name.match(/^(stress\/)?([^/]+)\/([^/]+)\/(memory_sweep|stress|spatial_lift)_alpha([\d.]+)(_seeds|_breaks)?$/);
  if (!m) return { title: name, sub: "", alpha: null };
  const alpha = Number(m[5]);
  const what = { stress: "Stress test: ", spatial_lift: "Spatial lift: " }[m[4]] ?? "";
  const view = { _seeds: ", each seed", _breaks: ", first severity over the target", "": ", mean over seeds" }[m[6] ?? ""];
  return {
    title: `${what}${DATASETS[m[2]] ?? m[2]} · ${m[3]}`,
    sub: `FPR target ${+(alpha * 100).toFixed(2)}%${view}`,
    alpha,
  };
}

export default function ResultsTable({ table, heading = true }: { table: ResultTable; heading?: boolean }) {
  const [sort, setSort] = useState<{ col: number; dir: 1 | -1 } | null>(null);
  const idx = (c: string) => table.columns.indexOf(c);
  // Hide folded suffix columns, and columns with no value at all (e.g. pixel metrics run without masks).
  const base = table.columns.filter(
    (c) =>
      !SUFFIXES.some((s) => c.endsWith(s) && idx(c.slice(0, -s.length)) >= 0) &&
      table.rows.some((r) => r[idx(c)] !== null),
  );
  const numeric = base.map((c) => table.rows.every((r) => typeof r[idx(c)] !== "string"));
  const { title, sub, alpha } = describe(table.name);

  const rows = [...table.rows];
  if (sort) {
    const i = idx(base[sort.col]);
    rows.sort((a, b) => {
      if (a[i] === null) return 1; // missing values last, either direction
      if (b[i] === null) return -1;
      return (a[i]! < b[i]! ? -1 : a[i]! > b[i]! ? 1 : 0) * sort.dir;
    });
  }
  const toggle = (col: number) =>
    setSort((s) => (s?.col === col ? (s.dir === 1 ? { col, dir: -1 } : null) : { col, dir: 1 }));

  const detail = (row: Cell[], c: string) => {
    const get = (s: string) => (idx(c + s) >= 0 ? row[idx(c + s)] : null);
    const [lo, hi, cl, ch] = SUFFIXES.map(get);
    const parts = [];
    if (typeof lo === "number" && typeof hi === "number" && lo !== hi) parts.push(`${fmt(lo)}–${fmt(hi)}`);
    if (typeof cl === "number" && typeof ch === "number") parts.push(`CI ${fmt(cl)}–${fmt(ch)}`);
    return parts.join(" · ");
  };

  // C4 targets: meets when FPR <= alpha; clearly breaks when the CI's lower bound is above it.
  const fprClass = (row: Cell[]) => {
    const f = row[idx("fpr")];
    const low = idx("fpr_ci_low") >= 0 ? row[idx("fpr_ci_low")] : null;
    if (alpha === null || typeof f !== "number") return "";
    if (typeof low === "number" && low > alpha) return " breaks";
    return f > alpha ? " over" : "";
  };

  return (
    <section className="table-block">
      {heading && (
        <header>
          <h2>{title}</h2>
          {sub && <p className="table-sub">{sub}</p>}
        </header>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {base.map((c, i) => (
                <th
                  key={c}
                  className={numeric[i] ? "num" : undefined}
                  aria-sort={sort?.col === i ? (sort.dir === 1 ? "ascending" : "descending") : undefined}
                >
                  <button type="button" onClick={() => toggle(i)}>
                    {LABELS[c] ?? c}
                    <span className="sort-mark" aria-hidden="true">
                      {sort?.col === i ? (sort.dir === 1 ? "↑" : "↓") : ""}
                    </span>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r}>
                {base.map((c, i) => {
                  const d = detail(row, c);
                  const cls = (numeric[i] ? "num" : "") + (c === "fpr" ? fprClass(row) : "");
                  return (
                    <td key={c} className={cls || undefined}>
                      {fmt(row[idx(c)], c)}
                      {d && <small>{d}</small>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
