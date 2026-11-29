"""Run summary (A3.1): the costs of every run of a dataset, from ``run.json`` files only.

One row per (category, setting), settings in ``report.SETTING_ORDER``: seeds, the coreset size
per seed and its mean (ASO's k* differs per seed), ``coreset_fraction`` mean / min / max,
``bank_mb`` mean, ``ms_per_image`` mean / min / max, ``setup_s`` mean, the row count, and the
devices and commits that wrote the runs.

**No score is read.** ``scores.parquet`` is never opened for data: its row count comes from the
parquet footer (``pyarrow.parquet.read_metadata``). Costs are not test results, so this table
can be posted before the review-zone band rule exists (protocol rule 4, A4.1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from argus.evaluation.report import SETTING_ORDER
from argus.evaluation.schema_check import RUN_KEYS

NOTE = "Costs only, from `run.json`; no score or metric is read."
SAME = ("dataset", "category", "setting")


def _read(run_json: Path) -> dict:
    try:
        info = json.loads(run_json.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{run_json}: unreadable run.json ({e})") from None
    if missing := [k for k in RUN_KEYS if k not in info]:
        raise ValueError(f"{run_json}: run.json lacks C2 keys {missing}")
    return info


def run_summary(
    scores_root: str | Path, dataset: str, categories: list[str] | None = None
) -> pd.DataFrame:
    """The cost table for ``scores_root/{dataset}/{category}/{setting}/seed{n}/run.json``.

    Raises FileNotFoundError when nothing is found, ValueError for an unreadable run.json, one
    without a C2 key, or runs of one (category, setting) that disagree on dataset, category or
    setting. Warns on stderr when the dataset's runs come from more than one device, since
    ``ms_per_image`` is then not comparable across the table.
    """
    base = Path(scores_root) / dataset
    if categories:
        cats = list(categories)
    else:
        cats = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    runs = []
    for cat in cats:
        for path in sorted((base / cat).glob("*/seed*/run.json")):
            info = _read(path)
            rows = pq.read_metadata(path.parent / "scores.parquet").num_rows  # footer only
            runs.append({"folder": path.parent, "info": info, "rows": rows,
                         "group": (cat, path.parent.parent.name)})  # fmt: skip
    if not runs:
        raise FileNotFoundError(f"no run.json under {base} for {cats or 'any category'}")
    groups: dict[tuple, list] = {}
    for r in runs:
        groups.setdefault(r["group"], []).append(r)
    order = {s: i for i, s in enumerate(SETTING_ORDER)}
    out = []
    keys = sorted(groups, key=lambda g: (g[0], order.get(g[1], len(order))))
    for cat, setting in keys:
        rs = groups[(cat, setting)]
        want = {"dataset": dataset, "category": cat, "setting": setting}
        for r in rs:
            if bad := {k: r["info"][k] for k in SAME if r["info"][k] != want[k]}:
                raise ValueError(f"{r['folder']}: run.json says {bad}, expected {want}")
        rs = sorted(rs, key=lambda r: r["info"]["seed"])
        df = pd.DataFrame([r["info"] for r in rs])
        out.append({
            "category": cat,
            "setting": setting,
            "seeds": len(rs),
            "seed_values": " / ".join(str(s) for s in df.seed),
            "coreset_size_per_seed": " / ".join(str(int(k)) for k in df.coreset_size),
            "coreset_size": df.coreset_size.mean(),
            "coreset_fraction": df.coreset_fraction.mean(),
            "coreset_fraction_min": df.coreset_fraction.min(),
            "coreset_fraction_max": df.coreset_fraction.max(),
            "bank_mb": df.bank_mb.mean(),
            "ms_per_image": df.ms_per_image.mean(),
            "ms_per_image_min": df.ms_per_image.min(),
            "ms_per_image_max": df.ms_per_image.max(),
            "setup_s": df.setup_s.mean(),
            "rows": _rows([r["rows"] for r in rs]),
            "devices": ", ".join(sorted(set(df.device))),
            "commits": ", ".join(sorted({str(c)[:7] for c in df.git_commit})),
        })  # fmt: skip
    table = pd.DataFrame(out)
    devices = sorted({d for ds in table.devices for d in ds.split(", ")})
    if len(devices) > 1:
        print(f"warning: {dataset} runs come from several devices {devices}; ms_per_image is "
              "not comparable across them", file=sys.stderr)  # fmt: skip
    return table


def _rows(counts: list[int]) -> str:
    """One number when every seed has the same row count, else the per-seed counts."""
    return str(counts[0]) if len(set(counts)) == 1 else " / ".join(map(str, counts))


def _num(x: float, nd: int) -> str:
    return f"{x:,.{nd}f}"


def to_markdown(df: pd.DataFrame, title: str) -> str:
    cols = ["Category", "Setting", "Seeds", "Coreset size per seed", "Mean size",
            "Fraction mean (min–max)", "Bank MB", "ms/image mean (min–max)", "Setup s", "Rows",
            "Device", "Commit"]  # fmt: skip
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        frac = f"{r.coreset_fraction:.4f}"
        if r.coreset_fraction_min != r.coreset_fraction_max:
            frac += f" ({r.coreset_fraction_min:.4f}–{r.coreset_fraction_max:.4f})"
        ms = f"{r.ms_per_image:.1f} ({r.ms_per_image_min:.1f}–{r.ms_per_image_max:.1f})"
        sizes = " / ".join(f"{int(k):,}" for k in r.coreset_size_per_seed.split(" / "))
        cells = [r.category, r.setting, str(r.seeds), sizes, _num(r.coreset_size, 0), frac,
                 _num(r.bank_mb, 2), ms, _num(r.setup_s, 2), r.rows, r.devices,
                 r.commits]  # fmt: skip
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", NOTE, ""]
    return "\n".join(lines)
