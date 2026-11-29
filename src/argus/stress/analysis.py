"""Stress analysis (task P4.1): does the clean tau keep its FPR promise as images drift?

For every C2 stress run (scores_stress/{perturbation}/{severity}/...), take tau from the
matching clean run's threshold file (never refitted, C2) and measure FPR and recall on the
perturbed eval_normal + test rows. Severity 0 is the clean run's own rows. Per protocol:
- exceeds: the first severity whose mean FPR over seeds is above alpha;
- clearly breaks: the first severity where even the lowest Wilson lower bound is above alpha.

Writes artifacts/results/stress/{dataset}/{category}/stress_alpha{a:g}{.csv,_seeds.csv,
_breaks.csv,.md}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from argus.calibration.tolerance import load_threshold
from argus.evaluation.operating_point import operating_point
from argus.evaluation.report import SETTING_ORDER, sort_settings, summarise
from argus.evaluation.schema_check import assert_valid

RATES = ("fpr", "recall")


def clean_run_of(stress_run: Path) -> Path:
    """scores_stress/{p}/{s}/rest -> scores/rest (C2)."""
    parts = Path(stress_run).parts
    i = parts.index("scores_stress")
    return Path(*parts[:i], "scores", *parts[i + 3 :])


def find_stress_runs(artifacts: Path, dataset: str, category: str) -> list[Path]:
    return sorted((artifacts / "scores_stress").glob(f"*/*/{dataset}/{category}/*/seed*/"))


def _rates(run: Path, tau: float) -> dict:
    df = pq.read_table(
        run / "scores.parquet", filters=[("role", "in", ["eval_normal", "test"])]
    ).to_pandas()
    op = operating_point(df.score, df.label, tau)
    return {
        "fpr": op.fpr,
        "fpr_ci_low": op.fpr_ci[0],
        "fpr_ci_high": op.fpr_ci[1],
        "recall": op.recall,
        "recall_ci_low": op.recall_ci[0],
        "recall_ci_high": op.recall_ci[1],
    }


def evaluate_stress(stress_run: Path, alpha: float, delta: float) -> dict:
    """One stress run at the clean tau. Raises FileNotFoundError if the clean run has none."""
    assert_valid(stress_run)
    tau = load_threshold(clean_run_of(stress_run), alpha, delta).tau  # lock before reading
    info = json.loads((stress_run / "run.json").read_text())
    keys = {k: info[k] for k in ("perturbation", "severity", "setting", "seed")}
    return keys | {"tau": tau} | _rates(stress_run, tau)


def first_breaks(summary: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Per (perturbation, setting): first severity that exceeds alpha / clearly breaks it."""
    rows = []
    for (pert, setting), g in summary.groupby(["perturbation", "setting"], sort=False):
        g = g.sort_values("severity")
        over = g[g.fpr > alpha].severity
        clear = g[g.fpr_ci_low > alpha].severity
        rows.append(
            {
                "perturbation": pert,
                "setting": setting,
                "exceeds_at": int(over.iloc[0]) if len(over) else None,
                "clearly_breaks_at": int(clear.iloc[0]) if len(clear) else None,
                "max_severity": int(g.severity.max()),
                "fpr_at_max": g.fpr.iloc[-1],
            }
        )
    return sort_settings(pd.DataFrame(rows), ["perturbation", "setting"])


def to_markdown(breaks: pd.DataFrame, title: str, alpha: float) -> str:
    settings = [s for s in SETTING_ORDER if s in set(breaks.setting)]
    lines = [f"## {title}", "", "First severity at which FPR exceeds the target:", ""]
    lines += ["| Perturbation | " + " | ".join(settings) + " |", "|---|" + "---|" * len(settings)]
    for pert, g in breaks.groupby("perturbation", sort=False):
        cells = []
        for s in settings:
            r = g[g.setting == s].iloc[0]
            if pd.isna(r.exceeds_at):
                cells.append(f"holds to {r.max_severity}")
            else:
                clear = (
                    "" if pd.isna(r.clearly_breaks_at) else f" (clearly {int(r.clearly_breaks_at)})"
                )
                cells.append(f"{int(r.exceeds_at)}{clear}")
        lines.append(f"| {pert} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Exceeds: mean FPR over seeds above {alpha:g}. Clearly: even the lowest per-seed 95%",
        "Wilson lower bound is above it. tau is the clean run's, never refitted.",
        "",
    ]
    return "\n".join(lines)


def build_stress_report(
    artifacts: Path, dataset: str, category: str, alpha: float, delta: float
) -> Path | None:
    """Write the stress tables for one target; None if no clean run has a tau for it."""
    runs = find_stress_runs(artifacts, dataset, category)
    if not runs:
        raise FileNotFoundError(f"no stress runs for {dataset}/{category} under {artifacts}")
    results, missing = [], set()
    for run in runs:
        try:
            results.append(evaluate_stress(run, alpha, delta))
        except FileNotFoundError:
            missing.add(clean_run_of(run))
    if missing:
        print(
            f"warning: alpha={alpha:g}: {len(missing)} clean run(s) have no threshold "
            "(run `argus report` first, or the target needs more calibration images); "
            "their stress runs are skipped",
            file=sys.stderr,
        )
    if not results:
        return None

    # Severity 0: the clean run's own rows, once per perturbation so every curve starts there.
    perts = sorted({r["perturbation"] for r in results})
    for clean in sorted({clean_run_of(r) for r in runs} - missing):
        info = json.loads((clean / "run.json").read_text())
        tau = load_threshold(clean, alpha, delta).tau
        base = {"severity": 0, "setting": info["setting"], "seed": info["seed"], "tau": tau}
        base |= _rates(clean, tau)
        results += [{"perturbation": p} | base for p in perts]

    keys = ["perturbation", "severity", "setting"]
    per_seed = sort_settings(pd.DataFrame(results), [*keys, "seed"])
    summary = summarise(per_seed, keys=keys, metrics=RATES, costs=())
    breaks = first_breaks(summary, alpha)

    out = artifacts / "results" / "stress" / dataset / category
    out.mkdir(parents=True, exist_ok=True)
    stem = f"stress_alpha{alpha:g}"
    summary.to_csv(out / f"{stem}.csv", index=False)
    per_seed.to_csv(out / f"{stem}_seeds.csv", index=False)
    breaks.to_csv(out / f"{stem}_breaks.csv", index=False)
    title = f"Stress: {dataset} / {category}, FPR target {alpha:g} (delta {delta:g})"
    (out / f"{stem}.md").write_text(to_markdown(breaks, title, alpha))
    return out / f"{stem}.csv"
