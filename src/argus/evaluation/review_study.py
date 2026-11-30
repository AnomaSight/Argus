"""Review-zone study (task A4.2): errors caught against items sent to a person.

``argus review-study`` evaluates every saved review zone (``argus review-zone``, A4.1) on the
protocol's evaluation rows and writes ``results/review_zone/{dataset}/``:

- ``review_zone_alpha{a:g}_seeds.csv``: one row per (category or ``pooled``, setting, seed, r):
  every ``BandOutcome`` field (CIs split into ``_ci_low``/``_ci_high``), the zone's edges and
  ranks, ``not_accepted`` (normals above ``tau_low``: G2's quantity), and on ISP-AD the same
  defect-side fields for point defects alone (``point_`` prefix);
- ``review_zone_alpha{a:g}.csv`` and ``.md``: seeds aggregated (mean, min-max, Wilson envelope;
  error rates over the seeds where they are defined, with ``*_seeds``), the empirical G1 / G2
  check, and the 1% operator illustration;
- ``review_zone_effects_alpha{a:g}.csv`` and ``.md``: each setting against ``m100``, and ``aso``
  against ``m1``, at fixed r >= 1.5 (the A3.4 reading rule).

The rules are the protocol's "Review zone (A4.1)" and "A4.2's analysis". The lock: each run's
zones are loaded with ``load_review_zone`` before any of its evaluation rows is read, and
``calib`` rows are never read. No width is chosen from the results (rule 4).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from argus.calibration.review_zone import band_outcome, load_review_zone
from argus.calibration.sample_size import min_calibration_size
from argus.evaluation.operating_point import wilson_interval
from argus.evaluation.report import find_runs, sort_settings
from argus.evaluation.sweep import COMPARISONS, POOLED, _moves

EPS = 1e-12  # float slack for "mean <= target" only (a mean of 0.1s can read 0.1000...02)
PREVALENCE = 0.01  # illustrative production defect share (protocol, "A4.2's analysis")
COUNTS = ("n_normal", "n_defect", "fp", "fn", "fp_caught", "fn_caught", "normals_reviewed",
          "defects_reviewed", "fp_left", "fn_left", "not_accepted")  # fmt: skip
POINT_COUNTS = ("point_n_defect", "point_fn", "point_fn_caught", "point_defects_reviewed",
                "point_fn_left")  # fmt: skip
ERROR_RATES = ("false_alarms_caught", "misses_caught", "errors_caught", "point_misses_caught")
GROUP_RATES = ("normal_review_rate", "defect_review_rate", "remaining_fpr",
               "remaining_miss_rate", "not_accepted_rate", "point_defect_review_rate",
               "point_remaining_miss_rate")  # fmt: skip
PLAIN_RATES = ("pooled_review_rate", "defect_share", "fp_caught_rate", "fn_caught_rate")
EFFECT_METRICS = ("misses_caught", "normal_review_rate", "remaining_miss_rate")


class ReviewStudyError(ValueError):
    """A band file is missing, or the runs cannot be compared."""


def _rate(x: int, n: int) -> float:
    return x / n if n else math.nan


def _ci(row: dict, name: str, x: int, n: int) -> None:
    row[f"{name}_ci_low"], row[f"{name}_ci_high"] = wilson_interval(x, n)


def _flat(o) -> dict:
    """A BandOutcome as a flat dict, each CI tuple split into _ci_low / _ci_high."""
    out = {}
    for k, v in asdict(o).items():
        if isinstance(v, tuple):
            out[f"{k.removesuffix('_ci')}_ci_low"], out[f"{k.removesuffix('_ci')}_ci_high"] = v
        else:
            out[k] = v
    return out


def _extras(row: dict) -> None:
    """Fields the study adds beside BandOutcome, from the counts."""
    row["not_accepted"] = row["normals_reviewed"] + row["fp_left"]
    row["not_accepted_rate"] = _rate(row["not_accepted"], row["n_normal"])
    _ci(row, "not_accepted_rate", row["not_accepted"], row["n_normal"])
    row["fp_caught_rate"] = _rate(row["fp_caught"], row["n_normal"])
    row["fn_caught_rate"] = _rate(row["fn_caught"], row["n_defect"])


def rates_from_counts(c: dict) -> dict:
    """Every rate of a row from its counts, with the same definitions as ``band_outcome``.

    Used for pooled rows, whose counts are sums over categories.
    """
    row = dict(c)
    n_normal, n_defect = c["n_normal"], c["n_defect"]
    row["false_alarms_caught"] = _rate(c["fp_caught"], c["fp"])
    row["misses_caught"] = _rate(c["fn_caught"], c["fn"])
    row["errors_caught"] = _rate(c["fp_caught"] + c["fn_caught"], c["fp"] + c["fn"])
    for name, x, n in (("normal_review_rate", c["normals_reviewed"], n_normal),
                       ("defect_review_rate", c["defects_reviewed"], n_defect),
                       ("remaining_fpr", c["fp_left"], n_normal),
                       ("remaining_miss_rate", c["fn_left"], n_defect)):  # fmt: skip
        row[name] = _rate(x, n)
        _ci(row, name, x, n)
    n = n_normal + n_defect
    row["pooled_review_rate"] = _rate(c["normals_reviewed"] + c["defects_reviewed"], n)
    row["defect_share"] = _rate(n_defect, n)
    _extras(row)
    if "point_n_defect" in c and not pd.isna(c["point_n_defect"]):
        _point_rates(row)
    return row


def _point_rates(row: dict) -> None:
    n = int(row["point_n_defect"])
    row["point_misses_caught"] = _rate(row["point_fn_caught"], row["point_fn"])
    row["point_defect_review_rate"] = _rate(row["point_defects_reviewed"], n)
    _ci(row, "point_defect_review_rate", int(row["point_defects_reviewed"]), n)
    row["point_remaining_miss_rate"] = _rate(row["point_fn_left"], n)
    _ci(row, "point_remaining_miss_rate", int(row["point_fn_left"]), n)


def _no_points(row: dict) -> None:
    for k in (*POINT_COUNTS, "point_misses_caught", "point_defect_review_rate",
              "point_remaining_miss_rate"):  # fmt: skip
        row[k] = math.nan
    for k in ("point_defect_review_rate", "point_remaining_miss_rate"):
        row[f"{k}_ci_low"] = row[f"{k}_ci_high"] = math.nan


def evaluate_run(run: Path, alphas: list[float], ratios: list[float], delta: float) -> list[dict]:
    """Every (alpha, r) of one run: the zones are loaded first (the lock), then its rows."""
    zones = {}
    for alpha in alphas:
        for r in ratios:
            try:
                zones[(alpha, r)] = load_review_zone(run, alpha, r, delta)
            except FileNotFoundError as e:
                raise ReviewStudyError(f"{e}; run `argus review-zone` for this run first") from None
    info = json.loads((run / "run.json").read_text())
    df = pq.read_table(
        run / "scores.parquet",
        columns=["role", "label", "defect_type", "score"],
        filters=[("role", "in", ["eval_normal", "test"])],  # never calib
    ).to_pandas()
    df = df[(df.label == 0) | ((df.label == 1) & (df.role == "test"))]
    s, y = df.score.to_numpy(np.float64), df.label.to_numpy()
    points = (y == 0) | (df.defect_type.to_numpy() == "points")
    has_points = bool(((y == 1) & points).any())
    rows = []
    for (alpha, r), zone in zones.items():
        row = {"dataset": info["dataset"], "category": info["category"],
               "setting": info["setting"], "seed": info["seed"], "alpha": alpha, "ratio": r,
               "empty_band": zone.empty, "tau_low": zone.tau_low, "tau": zone.tau,
               "tau_high": zone.tau_high, "rank": zone.rank, "rank_low": zone.rank_low}  # fmt: skip
        row |= _flat(band_outcome(s, y, zone))
        _extras(row)
        if has_points:
            p = band_outcome(s[points], y[points], zone)
            row |= {"point_n_defect": p.n_defect, "point_fn": p.fn, "point_fn_caught": p.fn_caught,
                    "point_defects_reviewed": p.defects_reviewed, "point_fn_left": p.fn_left,
                    "point_misses_caught": p.misses_caught,
                    "point_defect_review_rate": p.defect_review_rate,
                    "point_defect_review_rate_ci_low": p.defect_review_rate_ci[0],
                    "point_defect_review_rate_ci_high": p.defect_review_rate_ci[1],
                    "point_remaining_miss_rate": p.remaining_miss_rate,
                    "point_remaining_miss_rate_ci_low": p.remaining_miss_rate_ci[0],
                    "point_remaining_miss_rate_ci_high": p.remaining_miss_rate_ci[1]}  # fmt: skip
        else:
            _no_points(row)
        rows.append(row)
    return rows


def pooled_rows(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Per (setting, seed, alpha, r): counts summed over categories, rates from the sums."""
    rows = []
    keys = ["setting", "seed", "alpha", "ratio"]
    for key, g in per_seed.groupby(keys, sort=False):
        c = {k: int(g[k].sum()) for k in COUNTS}
        if g.point_n_defect.notna().all():
            c |= {k: int(g[k].sum()) for k in POINT_COUNTS}
        row = dict(zip(keys, key, strict=True))
        row |= {"dataset": g.dataset.iloc[0], "category": POOLED, "categories": len(g),
                "empty_band": bool(g.empty_band.all())}  # fmt: skip
        row |= rates_from_counts(c)
        if "point_n_defect" not in c:
            _no_points(row)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(per_seed: pd.DataFrame, prevalence: float = PREVALENCE) -> pd.DataFrame:
    """One row per (category, setting, alpha, r): the protocol's seed aggregation and checks."""
    out = []
    keys = ["category", "setting", "alpha", "ratio"]
    for key, g in per_seed.groupby(keys, sort=False):
        alpha, r = key[2], key[3]
        row = dict(zip(keys, key, strict=True)) | {"dataset": g.dataset.iloc[0],
                                                    "seeds": len(g),
                                                    "empty_band": bool(g.empty_band.all()),
                                                    "n_normal": g.n_normal.mean(),
                                                    "n_defect": g.n_defect.mean()}  # fmt: skip
        for m in (*GROUP_RATES, *PLAIN_RATES, *ERROR_RATES):
            row |= {m: g[m].mean(), f"{m}_min": g[m].min(), f"{m}_max": g[m].max()}
            if m in GROUP_RATES:
                row |= {f"{m}_ci_low": g[f"{m}_ci_low"].min(),
                        f"{m}_ci_high": g[f"{m}_ci_high"].max()}  # fmt: skip
            if m in ERROR_RATES:
                row[f"{m}_seeds"] = int(g[m].notna().sum())
        row["g1_meets"] = bool(row["remaining_fpr"] <= alpha + EPS)
        row["g1_clearly_breaks"] = bool(row["remaining_fpr_ci_low"] > alpha)
        row["g2_meets"] = bool(row["not_accepted_rate"] <= r * alpha + EPS)
        row["g2_clearly_breaks"] = bool(row["not_accepted_rate_ci_low"] > r * alpha)
        p = prevalence
        row["prevalence"] = p
        row["sent_to_review_per_1000"] = 1000 * ((1 - p) * row["normal_review_rate"]
                                                 + p * row["defect_review_rate"])  # fmt: skip
        row["defects_rescued_per_1000"] = 1000 * p * row["fn_caught_rate"]
        row["false_alarms_avoided_per_1000"] = 1000 * (1 - p) * row["fp_caught_rate"]
        row["defects_auto_accepted_per_1000"] = 1000 * p * row["remaining_miss_rate"]
        out.append(row)
    table = pd.DataFrame(out)
    return sort_settings(table, ["category", "setting", "ratio"]) if len(table) else table


def effects(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Each setting against m100, and aso against m1, at fixed alpha and r >= 1.5."""
    out = []
    for (cat, alpha, r), g in per_seed.groupby(["category", "alpha", "ratio"], sort=False):
        if r < 1.5:
            continue
        by = {s: x.set_index("seed").sort_index() for s, x in g.groupby("setting")}
        for setting, ref in COMPARISONS:
            a, b = by[setting], by[ref]
            if list(a.index) != list(b.index):
                raise ReviewStudyError(f"{cat}: {setting} and {ref} have different seeds")
            row = {"category": cat, "alpha": alpha, "ratio": r, "setting": setting,
                   "reference": ref}  # fmt: skip
            for m in EFFECT_METRICS:
                d = a[m] - b[m]
                row |= {f"delta_{m}": d.mean(), f"delta_{m}_min": d.min(),
                        f"delta_{m}_max": d.max(), f"{m}_moves": _moves(a[m], b[m])}  # fmt: skip
            row["moves"] = any(row[f"{m}_moves"] for m in EFFECT_METRICS)
            out.append(row)
    return pd.DataFrame(out)


def _cell(r, m: str, ci: bool = False) -> str:
    if math.isnan(r[m]):
        return "n/a"
    text = f"{r[m]:.3f}"
    if r["seeds"] > 1 and r[f"{m}_min"] != r[f"{m}_max"]:
        text += f" ({r[f'{m}_min']:.3f}–{r[f'{m}_max']:.3f})"
    if ci:
        text += f"<br>CI {r[f'{m}_ci_low']:.3f}–{r[f'{m}_ci_high']:.3f}"
    return text


def _err(r, m: str) -> str:
    n = int(r[f"{m}_seeds"])
    return "n/a (0 seeds)" if n == 0 else f"{_cell(r, m)}, {n} seed{'s' * (n != 1)}"


def _guarantee(meets: bool, breaks: bool) -> str:
    return "clearly breaks" if breaks else ("meets" if meets else "above, not clearly")


def to_markdown(table: pd.DataFrame, title: str) -> str:
    """One table: rows = setting x r for one (category, alpha)."""
    points = bool(table.point_misses_caught_seeds.sum() > 0) if len(table) else False
    cols = ["Setting", "r", "Normals reviewed", "Defects reviewed", "Misses caught (seeds)",
            "False alarms caught (seeds)"]  # fmt: skip
    cols += ["Point misses caught (seeds)"] * points
    cols += ["Remaining FPR", "Remaining miss rate", "G1", "G2"]
    lines = [f"#### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        cells = [r.setting, f"{r.ratio:g}", _cell(r, "normal_review_rate", ci=True),
                 _cell(r, "defect_review_rate", ci=True), _err(r, "misses_caught"),
                 _err(r, "false_alarms_caught")]  # fmt: skip
        cells += [_err(r, "point_misses_caught")] * points
        cells += [_cell(r, "remaining_fpr", ci=True), _cell(r, "remaining_miss_rate", ci=True),
                  _guarantee(r.g1_meets, r.g1_clearly_breaks),
                  _guarantee(r.g2_meets, r.g2_clearly_breaks)]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    share = table.defect_share.mean()
    lines += [
        "",
        f"Defect share of the evaluation rows: {share:.3f}. Mean over seeds, (min–max); CI is the",
        "95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that",
        "had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted",
        "against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in",
        "A4.1, not chosen from these results).",
        "",
    ]
    return "\n".join(lines)


def _signed(r, m: str) -> str:
    if math.isnan(r[f"delta_{m}"]):
        return "n/a"
    return f"{r[f'delta_{m}']:+.3f} ({r[f'delta_{m}_min']:+.3f} to {r[f'delta_{m}_max']:+.3f})"


def effects_markdown(table: pd.DataFrame, title: str, moving_only: bool = False) -> str:
    cols = ["Row", "r", "Comparison", "Δ Misses caught", "Δ Normal review rate",
            "Δ Remaining miss rate", "Moves"]  # fmt: skip
    lines = [f"#### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    names = {"misses_caught": "misses caught", "normal_review_rate": "normal review",
             "remaining_miss_rate": "remaining miss"}  # fmt: skip
    rows = table[table.moves] if moving_only else table
    for _, r in rows.iterrows():
        moved = [f"{names[m]} {'↑' if r[f'delta_{m}'] > 0 else '↓'}" for m in EFFECT_METRICS
                 if r[f"{m}_moves"]]  # fmt: skip
        lines.append("| " + " | ".join([r.category, f"{r.ratio:g}", f"{r.setting} vs {r.reference}",
                                        *(_signed(r, m) for m in EFFECT_METRICS),
                                        ", ".join(moved) or "—"]) + " |")  # fmt: skip
    if moving_only and rows.empty:
        lines.append("| none | | | | | | |")
    lines += ["", "Δ = setting − reference per seed (paired), mean (min to max). A metric moves",
              "when the per-seed ranges do not overlap (the A3.4 reading rule).", ""]  # fmt: skip
    return "\n".join(lines)


def _supported(runs: list[Path], alpha: float, delta: float) -> bool:
    """Whether the runs' calibration size supports alpha (m from a C4 threshold file)."""
    for run in runs:
        for f in sorted((run / "thresholds").glob("alpha*_delta*.json")):
            return json.loads(f.read_text())["m"] >= min_calibration_size(alpha, delta)
    raise ReviewStudyError(f"{runs[0]}: no C4 threshold file; run `argus report` first")


def build_review_study(
    artifacts: Path,
    dataset: str,
    categories: list[str],
    alphas: list[float],
    ratios: list[float],
    delta: float,
    prevalence: float = PREVALENCE,
) -> list[Path]:
    """Write the per-seed, aggregated and effects files per supported target."""
    runs = {c: find_runs(artifacts, dataset, c) for c in categories}
    if missing := [c for c, rs in runs.items() if not rs]:
        raise ReviewStudyError(f"no runs under {artifacts / 'scores' / dataset} for {missing}")
    every = [r for rs in runs.values() for r in rs]
    alphas = [a for a in alphas if _supported(every, a, delta)]
    out = Path(artifacts) / "results" / "review_zone" / dataset
    out.mkdir(parents=True, exist_ok=True)
    rows = [row for run in every for row in evaluate_run(run, alphas, ratios, delta)]
    per_seed_all = pd.DataFrame(rows)
    written = []
    for alpha in alphas:
        per = per_seed_all[per_seed_all.alpha == alpha]
        per = pd.concat([per, pooled_rows(per)], ignore_index=True)
        per = sort_settings(per, ["category", "setting", "seed", "ratio"])
        stem = f"review_zone_alpha{alpha:g}"
        per.to_csv(out / f"{stem}_seeds.csv", index=False)
        agg = aggregate(per, prevalence)
        agg.to_csv(out / f"{stem}.csv", index=False)
        order = [*categories, POOLED]
        md = [to_markdown(agg[agg.category == c], f"{dataset} / {c}, FPR target {alpha:g}")
              for c in order]  # fmt: skip
        (out / f"{stem}.md").write_text("\n".join(md))
        eff = effects(per)
        eff["order"] = eff.category.map({c: i for i, c in enumerate(order)})
        eff = eff.sort_values(["order", "ratio"], kind="stable").drop(columns="order")
        eff.to_csv(out / f"review_zone_effects_alpha{alpha:g}.csv", index=False)
        (out / f"review_zone_effects_alpha{alpha:g}.md").write_text(
            effects_markdown(eff, f"{dataset}: review zone against memory, FPR target {alpha:g}")
        )
        written.append(out / f"{stem}.csv")
    return written
