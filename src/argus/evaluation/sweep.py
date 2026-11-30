"""Pooled rows and memory effects from ``argus report``'s per-seed tables (task A3.4).

``argus sweep-summary`` reads ``results/{dataset}/{category}/memory_sweep_alpha{a:g}_seeds.csv``
for every category and writes, into ``results/{dataset}/``:

- ``memory_sweep_pooled_alpha{a:g}{.csv,.md,_seeds.csv}``: the categories taken as one
  inspection system, each with its own tau (protocol, "Pooled over ISP-AD modalities"). Per seed,
  FPR, recall and point recall come from counts summed over categories, with Wilson intervals
  on the sums; image AUROC, pixel AUROC and PRO are the mean of the categories (macro); costs
  are the mean. Seeds are then summarised by ``report.summarise``, so the table has the same
  format as a per-category one. Counts are pooled across categories, never across seeds.
- ``memory_sweep_effects_alpha{a:g}{.csv,.md}``: each setting against ``m100``, and ``aso``
  against ``m1``, per category and pooled (protocol, "Reading a memory effect"): the paired
  per-seed difference, mean (min-max); a metric **moves** when the two per-seed ranges do not
  overlap (strictly); image AUROC is **flat** when |mean delta| <= 0.01; **hidden cost** is a
  flat AUROC while FPR, recall or point recall moves.

It never opens ``scores.parquet``: everything comes from the per-seed CSVs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from argus.evaluation.operating_point import wilson_interval
from argus.evaluation.report import METRICS, POINT, sort_settings, summarise
from argus.evaluation.report import to_markdown as report_markdown

COMPARISONS = (("m10", "m100"), ("m1", "m100"), ("aso", "m100"), ("aso", "m1"))
EFFECT_METRICS = ("fpr", "recall", POINT, "image_auroc")
MACRO = ("image_auroc", "pixel_auroc", "pro")
COSTS = ("bank_mb", "ms_per_image", "setup_s")
FLAT = 0.01  # |mean delta image AUROC| at or below this is flat (A2.7's 1-point band)
EPS = 1e-12  # float slack for the flat edge only; "moves" uses exact range comparisons
POOLED = "pooled"


class SweepError(ValueError):
    """The per-seed tables cannot be pooled or compared."""


def seeds_path(artifacts: Path, dataset: str, category: str, alpha: float) -> Path:
    return (Path(artifacts) / "results" / dataset / category
            / f"memory_sweep_alpha{alpha:g}_seeds.csv")  # fmt: skip


def _count(rate: pd.Series, n: pd.Series, what: str, where: str) -> np.ndarray:
    x = rate.to_numpy(float) * n.to_numpy(float)
    if not np.all(np.abs(x - np.round(x)) <= 1e-9):
        raise SweepError(f"{where}: {what} x n is not an integer count: {x.tolist()}")
    return np.round(x).astype(int)


def load_seeds(artifacts: Path, dataset: str, categories: list[str], alpha: float) -> dict:
    """category -> its per-seed frame; refuses missing tables or mismatched seed/setting sets."""
    frames = {}
    for cat in categories:
        path = seeds_path(artifacts, dataset, cat, alpha)
        if not path.is_file():
            raise SweepError(f"{path}: missing; run `argus report --dataset {dataset} "
                             f"--category {cat}` first")  # fmt: skip
        df = pd.read_csv(path)
        if df.duplicated(["setting", "seed"]).any():
            raise SweepError(f"{path}: more than one row per (setting, seed)")
        df["fp"] = _count(df.fpr, df.n_normal, "fpr", str(path))
        df["tp"] = _count(df.recall, df.n_defect, "recall", str(path))
        frames[cat] = df
    keys = {cat: set(zip(df.setting, df.seed, strict=True)) for cat, df in frames.items()}
    first = next(iter(keys.values()))
    if bad := [c for c, k in keys.items() if k != first]:
        raise SweepError(f"alpha={alpha:g}: (setting, seed) sets differ between "
                         f"{categories[0]} and {bad}")  # fmt: skip
    return frames


def pooled_seeds(frames: dict) -> pd.DataFrame:
    """One pooled row per (setting, seed): summed counts with Wilson CIs, macro AUROCs."""
    rows = []
    allrows = pd.concat(frames.values(), keys=list(frames), names=["category"]).reset_index(0)
    for (setting, seed), g in allrows.groupby(["setting", "seed"], sort=False):
        n_normal, n_defect = int(g.n_normal.sum()), int(g.n_defect.sum())
        fp, tp = int(g.fp.sum()), int(g.tp.sum())
        row = {"setting": setting, "seed": seed, "categories": len(g),
               "fpr": fp / n_normal, "recall": tp / n_defect}  # fmt: skip
        row["fpr_ci_low"], row["fpr_ci_high"] = wilson_interval(fp, n_normal)
        row["recall_ci_low"], row["recall_ci_high"] = wilson_interval(tp, n_defect)
        if g.n_point.notna().all():
            n_point, flagged = int(g.n_point.sum()), int(g.flagged_point.sum())
            row |= {POINT: flagged / n_point, "n_point": n_point, "flagged_point": flagged}
            row[f"{POINT}_ci_low"], row[f"{POINT}_ci_high"] = wilson_interval(flagged, n_point)
        else:
            row |= dict.fromkeys((POINT, "n_point", "flagged_point", f"{POINT}_ci_low",
                                  f"{POINT}_ci_high"), math.nan)  # fmt: skip
        row |= {"n_normal": n_normal, "n_defect": n_defect, "fp": fp, "tp": tp}
        row |= {m: g[m].mean() for m in MACRO}
        row |= {c: g[c].mean() for c in COSTS}
        rows.append(row)
    return sort_settings(pd.DataFrame(rows), ["setting", "seed"])


def _moves(a: pd.Series, b: pd.Series) -> bool:
    """Per-seed ranges of a and b do not overlap (touching ranges overlap)."""
    if a.isna().any() or b.isna().any():
        return False
    return bool(a.max() < b.min() or a.min() > b.max())


def effects(per_seed: pd.DataFrame, row: str, alpha: float) -> list[dict]:
    """The comparisons of one row (a category or pooled) at one target."""
    out = []
    by = {s: g.set_index("seed").sort_index() for s, g in per_seed.groupby("setting")}
    for setting, ref in COMPARISONS:
        a, b = by[setting], by[ref]
        if list(a.index) != list(b.index):
            raise SweepError(f"{row}: {setting} and {ref} have different seeds")
        r = {"row": row, "setting": setting, "reference": ref, "seeds": len(a)}
        for m in EFFECT_METRICS:
            d = a[m] - b[m]
            r |= {f"delta_{m}": d.mean(), f"delta_{m}_min": d.min(), f"delta_{m}_max": d.max()}
            r[f"{'point_recall' if m == POINT else m}_moves"] = _moves(a[m], b[m])
        r["auroc_flat"] = bool(abs(r["delta_image_auroc"]) <= FLAT + EPS)
        moved = r["fpr_moves"] or r["recall_moves"] or r["point_recall_moves"]
        r["hidden_cost"] = r["auroc_flat"] and moved
        r["fpr"] = a.fpr.mean()
        r["fpr_meets"] = bool(a.fpr.mean() <= alpha)
        r["fpr_clearly_breaks"] = bool(a.fpr_ci_low.min() > alpha)
        out.append(r)
    return out


def _delta(r, m: str) -> str:
    if math.isnan(r[f"delta_{m}"]):
        return "n/a"
    return f"{r[f'delta_{m}']:+.3f} ({r[f'delta_{m}_min']:+.3f} to {r[f'delta_{m}_max']:+.3f})"


def effects_markdown(table: pd.DataFrame, title: str) -> str:
    cols = ["Row", "Comparison", "Δ FPR", "Δ Recall", "Δ Point recall", "Δ Image AUROC",
            "AUROC flat", "Moves", "Hidden cost", "FPR (meets / clearly breaks)"]  # fmt: skip
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    names = {"fpr": "FPR", "recall": "recall", "point_recall": "point recall"}
    for _, r in table.iterrows():
        moved = []
        for key, m in (("fpr", "fpr"), ("recall", "recall"), ("point_recall", POINT)):
            if r[f"{key}_moves"]:
                moved.append(f"{names[key]} {'↑' if r[f'delta_{m}'] > 0 else '↓'}")
        verdict = "clearly breaks" if r.fpr_clearly_breaks else (
            "meets" if r.fpr_meets else "above α, not clearly")  # fmt: skip
        cells = [r.row, f"{r.setting} vs {r.reference}", _delta(r, "fpr"), _delta(r, "recall"),
                 _delta(r, POINT), _delta(r, "image_auroc"), "yes" if r.auroc_flat else "no",
                 ", ".join(moved) or "—", "**yes**" if r.hidden_cost else "no",
                 f"{r.fpr:.3f}, {verdict}"]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Δ = setting − reference per seed (paired), mean (min to max). A metric moves when the",
        "two settings' per-seed ranges do not overlap; touching ranges overlap. AUROC is flat",
        f"when |mean Δ| ≤ {FLAT:g}. Hidden cost = flat AUROC while FPR, recall or point recall",
        "moves. Anything not marked as moving is not resolved. FPR column: the setting's mean",
        "FPR and whether it meets the target or clearly breaks it (protocol, A3.4).",
        "",
    ]
    return "\n".join(lines)


def build_sweep_summary(
    artifacts: Path, dataset: str, categories: list[str], alpha: float
) -> tuple[Path, Path] | None:
    """Write the pooled and effects files for one target; None if no category has a table."""
    base = Path(artifacts) / "results" / dataset
    if absent := [c for c in categories if not (base / c).is_dir()]:
        raise SweepError(f"no results folder for {absent} under {base}; run `argus report`")
    paths = [seeds_path(artifacts, dataset, c, alpha) for c in categories]
    if not any(p.is_file() for p in paths):
        return None  # `report` skipped this target everywhere (too few calibration images)
    frames = load_seeds(artifacts, dataset, categories, alpha)
    out = Path(artifacts) / "results" / dataset
    pooled = pooled_seeds(frames)
    stem = f"memory_sweep_pooled_alpha{alpha:g}"
    pooled.to_csv(out / f"{stem}_seeds.csv", index=False)
    summary = summarise(pooled, metrics=(*METRICS, POINT))
    summary.to_csv(out / f"{stem}.csv", index=False)
    title = f"{dataset} / pooled over {', '.join(categories)}, FPR target {alpha:g}"
    (out / f"{stem}.md").write_text(report_markdown(summary, title))
    rows = []
    for cat, df in frames.items():
        rows += effects(df, cat, alpha)
    rows += effects(pooled, POOLED, alpha)
    table = pd.DataFrame(rows)
    eff = f"memory_sweep_effects_alpha{alpha:g}"  # not Path.with_suffix: "0.1" has a dot
    table.to_csv(out / f"{eff}.csv", index=False)
    (out / f"{eff}.md").write_text(
        effects_markdown(table, f"{dataset}: memory effects, FPR target {alpha:g}")
    )
    return out / f"{stem}.csv", out / f"{eff}.csv"


def categories_with_tables(artifacts: Path, dataset: str, configured: list[str]) -> list[str]:
    """The configured categories, in config order, that have a results folder."""
    base = Path(artifacts) / "results" / dataset
    cats = [c for c in configured if (base / c).is_dir()]
    if not cats:
        raise SweepError(f"no per-category results under {base}; run `argus report` first")
    return cats
