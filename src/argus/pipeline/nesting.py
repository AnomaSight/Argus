"""Nesting check (A3.3): a smaller memory bank never gives a lower score.

m10, m1 and aso are prefixes of one greedy order and m100 holds every support patch (protocol,
"Memory settings"), so each smaller bank is a subset of the larger ones. With exact nearest-
neighbour search (A1.5) an image's score can therefore only rise as the bank shrinks:

    m100 <= m10 <= big <= small        per image,

where big and small are m1 and aso ordered by coreset size (equal sizes are the same prefix,
so their scores must be equal). Comparisons are exact; there is no tolerance.

Reads only ``run.json`` (``coreset_size``) and the ``image_id`` and ``score`` columns of the four
``scores.parquet`` files of each (category, seed). No label, role or metric is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SETTINGS = ("m100", "m10", "m1", "aso")
SHOW = 5  # violating image ids named per pair


class NestingError(ValueError):
    """The four folders of a (category, seed) cannot be compared."""


def _load(run: Path) -> tuple[int, dict[str, float]]:
    if not (run / "run.json").is_file():
        raise NestingError(f"{run}: missing (every setting is needed for the chain)")
    size = int(json.loads((run / "run.json").read_text())["coreset_size"])
    t = pq.read_table(run / "scores.parquet", columns=["image_id", "score"])
    ids, scores = t.column("image_id").to_pylist(), t.column("score").to_numpy()
    return size, dict(zip(ids, scores, strict=True))


def check_chain(base: Path, seed: str) -> dict:
    """One (category, seed): ``base`` is scores/{dataset}/{category}, ``seed`` like seed20260801."""
    loaded = {s: _load(base / s / seed) for s in SETTINGS}
    sizes = {s: loaded[s][0] for s in SETTINGS}
    ids = sorted(loaded["m100"][1])
    for s in SETTINGS[1:]:
        if set(loaded[s][1]) != set(ids):
            raise NestingError(f"{base / s / seed}: its images differ from m100's")
    if sizes["aso"] > sizes["m10"]:
        raise NestingError(f"{base / 'aso' / seed}: aso has {sizes['aso']:,} patches, more "
                           f"than m10's {sizes['m10']:,} (ASO is capped at 10%)")  # fmt: skip
    big, small = ("aso", "m1") if sizes["aso"] >= sizes["m1"] else ("m1", "aso")
    order = ("m100", "m10", big, small)
    score = {s: np.array([loaded[s][1][i] for i in ids]) for s in SETTINGS}
    pairs = []
    for left, right in zip(order, order[1:], strict=False):
        a, b = score[left], score[right]
        bad = a != b if sizes[left] == sizes[right] else a > b
        pairs.append({
            "pair": f"{left} ≤ {right}",
            "violations": int(bad.sum()),
            "violating_ids": [ids[i] for i in np.flatnonzero(bad)[:SHOW]],
            "identical_share": float(np.mean(a == b)),
        })  # fmt: skip
    return {"category": base.name, "seed": seed.removeprefix("seed"), "images": len(ids),
            "sizes": sizes, "order": " ≤ ".join(order), "pairs": pairs,
            "violations": sum(p["violations"] for p in pairs)}  # fmt: skip


def check_nesting(
    scores_root: str | Path, dataset: str, categories: list[str] | None = None
) -> list[dict]:
    """Every (category, seed) chain of a dataset. Raises NestingError or FileNotFoundError."""
    root = Path(scores_root) / dataset
    cats = list(categories) if categories else sorted(
        p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []  # fmt: skip
    chains = []
    for cat in cats:
        seeds = sorted({p.name for s in SETTINGS for p in (root / cat / s).glob("seed*")})
        chains += [check_chain(root / cat, seed) for seed in seeds]
    if not chains:
        raise FileNotFoundError(f"no runs under {root} for {cats or 'any category'}")
    return chains


def to_markdown(chains: list[dict], title: str) -> str:
    cols = ["Category", "Seed", "Images", "m100 / m10 / m1 / aso", "Order", "Violations",
            "Identical scores per pair"]  # fmt: skip
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for c in chains:
        sizes = " / ".join(f"{c['sizes'][s]:,}" for s in SETTINGS)
        viol = " / ".join(str(p["violations"]) for p in c["pairs"])
        same = " / ".join(f"{100 * p['identical_share']:.1f}%" for p in c["pairs"])
        lines.append(f"| {c['category']} | {c['seed']} | {c['images']} | {sizes} | "
                     f"{c['order']} | {viol} | {same} |")  # fmt: skip
    lines += [
        "",
        "Per image, a smaller bank must give a score at least as high (exact comparison, no",
        "tolerance); violations and identical-score shares are per adjacent pair of the order.",
        "Only `image_id` and `score` are read: no label, role or metric.",
        "",
    ]
    return "\n".join(lines)
