"""Is a regenerated results table "the same table" as a reference? (5.4, D4)

    python scripts/compare_tables.py NEW REF [--ref-heading TEXT] [--after TEXT]
                                     [--n-normal N] [--n-defect N] [--n-point N]

NEW and REF are both ``argus report`` Markdown (a ``memory_sweep_alpha*.md``, or a table pasted
into ``docs/results.md``) or both per-seed CSVs (``*_seeds.csv``). In a Markdown file the first
table is used, or the first after the heading line containing ``--ref-heading`` (searched after
the line containing ``--after``, if given). Rows are matched by their first column.

**The rule** (README, "Check what you got"):

- **Timing columns are excluded:** ``ms/image`` / ``ms_per_image`` and ``Setup s`` /
  ``setup_s``. They are measured on the machine and never reproduce.
- **identical:** every other cell is the same text.
- **within tolerance:** a cell differs only where the features can differ across devices in
  the last float bits, and then by at most one image per seed: FPR by 1/n_normal, recall by
  1/n_defect, point recall by 1/n_point (each number in the cell: mean, min, max, CI bounds),
  and image AUROC by 0.002. Markdown prints 3 decimals, so 0.001 of rounding is allowed on top.
- **DIFFERENT:** anything else (another column, a larger change, a missing row). It is
  investigated, not accepted.

n_normal, n_defect and n_point come from the flags, else from the ``*_seeds.csv`` next to a
Markdown NEW (its first row), else from each CSV row itself. Exit 0 for identical or within
tolerance, 1 for DIFFERENT, 2 for a malformed or missing table.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

TIMING = {"ms/image", "setup s", "ms_per_image", "setup_s"}
AUROC_TOL = 0.002
ROUNDING = 0.001  # two values printed to 3 decimals can differ by this much from rounding
NUM = re.compile(r"[+\-−]?\d+(?:\.\d+)?")


class TableError(ValueError):
    pass


@dataclass
class Table:
    header: list[str]
    rows: dict[str, list[str]]  # first column -> cells (first column included)
    markdown: bool


def _cells(line: str) -> list[str]:
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        raise TableError(f"not a table row: {line!r}")
    return [c.strip() for c in s[1:-1].split("|")]


def read_markdown(path: Path, heading: str | None = None, after: str | None = None) -> Table:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = 0
    if after:
        hits = [i for i, line in enumerate(lines) if after in line]
        if not hits:
            raise TableError(f"{path}: no line contains {after!r}")
        start = hits[0]
    if heading:
        hits = [i for i in range(start, len(lines))
                if lines[i].lstrip().startswith("#") and heading in lines[i]]  # fmt: skip
        if not hits:
            raise TableError(f"{path}: no heading contains {heading!r}")
        start = hits[0] + 1
    i = start
    while i < len(lines) and not lines[i].lstrip().startswith("|"):
        if heading and lines[i].lstrip().startswith("#"):
            raise TableError(f"{path}: no table under the heading {heading!r}")
        i += 1
    block = []
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        block.append(lines[i])
        i += 1
    if len(block) < 3:
        raise TableError(f"{path}: no table with a header, a separator and a row")
    header = _cells(block[0])
    if not all(re.fullmatch(r":?-{3,}:?", c) for c in _cells(block[1])):
        raise TableError(f"{path}: the second table line is not a separator")
    rows = {}
    for line in block[2:]:
        cells = _cells(line)
        if len(cells) != len(header):
            raise TableError(f"{path}: row {cells[0]!r} has {len(cells)} cells, not {len(header)}")
        if cells[0] in rows:
            raise TableError(f"{path}: duplicate row {cells[0]!r}")
        rows[cells[0]] = cells
    return Table(header, rows, markdown=True)


def read_csv(path: Path) -> Table:
    with Path(path).open(newline="", encoding="utf-8") as f:
        data = list(csv.reader(f))
    if len(data) < 2:
        raise TableError(f"{path}: no header and rows")
    header = data[0]
    keys = [k for k in ("setting", "seed") if k in header] or [header[0]]
    idx = [header.index(k) for k in keys]
    rows = {}
    for cells in data[1:]:
        if len(cells) != len(header):
            raise TableError(f"{path}: a row has {len(cells)} cells, not {len(header)}")
        key = "/".join(cells[i] for i in idx)
        if key in rows:
            raise TableError(f"{path}: duplicate row {key!r}")
        rows[key] = cells
    return Table(header, rows, markdown=False)


def read_table(path: Path, heading=None, after=None) -> Table:
    if not Path(path).is_file():
        raise TableError(f"{path}: no such file")
    if str(path).endswith(".csv"):
        return read_csv(path)
    return read_markdown(path, heading, after)


def kind(column: str) -> str | None:
    c = column.lower().replace("_", " ")
    if "point" in c and "recall" in c:
        return "point"
    if c.startswith("recall"):
        return "defect"
    if c.startswith("fpr"):
        return "normal"
    if c.startswith("image auroc"):
        return "auroc"
    return None


def _nums(cell: str) -> list[float]:
    return [float(x.replace("−", "-")) for x in NUM.findall(cell)]


def seeds_counts(new: Path) -> dict[str, float]:
    """n_normal, n_defect, n_point from the *_seeds.csv next to a Markdown table."""
    p = Path(new)
    sib = p.with_name(p.name.removesuffix(".md") + "_seeds.csv")
    if not sib.is_file():
        return {}
    with sib.open(newline="", encoding="utf-8") as f:
        first = next(csv.DictReader(f), None)
    out = {}
    for k in ("n_normal", "n_defect", "n_point"):
        try:
            out[k] = float(first[k]) if first else float("nan")
        except (KeyError, TypeError, ValueError):
            pass
    return {k: v for k, v in out.items() if v == v and v > 0}


def compare(new: Table, ref: Table, counts: dict[str, float]) -> tuple[str, list[str]]:
    """('identical' | 'within tolerance' | 'DIFFERENT', notes)."""
    if new.markdown != ref.markdown:
        raise TableError("compare Markdown with Markdown and CSV with CSV")
    cols = [c for c in ref.header if c.lower() not in TIMING]
    missing = [c for c in cols if c not in new.header]
    extra = [c for c in new.header if c.lower() not in TIMING and c not in ref.header]
    diffs, worst = [], {}
    if missing or extra:
        diffs.append(f"columns differ (missing {missing}, extra {extra})")
    if set(new.rows) != set(ref.rows):
        diffs.append(f"rows differ ({sorted(ref.rows)} vs {sorted(new.rows)})")
    slack = ROUNDING if ref.markdown else 1e-9
    for key in ref.rows:
        if key not in new.rows:
            continue
        for c in cols:
            if c not in new.header:
                continue
            a, b = new.rows[key][new.header.index(c)], ref.rows[key][ref.header.index(c)]
            if a == b:
                continue
            k = kind(c)
            na, nb = _nums(a), _nums(b)
            n_key = {"normal": "n_normal", "defect": "n_defect", "point": "n_point"}.get(k)
            if n_key and not ref.markdown and n_key in ref.header:
                n = float(ref.rows[key][ref.header.index(n_key)])
            else:
                n = counts.get(n_key) if n_key else None
            if k == "auroc":
                tol = AUROC_TOL + slack
            elif k and n:
                tol = 1 / n + slack
            else:
                tol = None
            if tol is None or len(na) != len(nb) or not na:
                diffs.append(f"{key} {c}: {a!r} vs {b!r}")
                continue
            dev = max(abs(x - y) for x, y in zip(na, nb, strict=True))
            if dev > tol:
                diffs.append(f"{key} {c}: {a!r} vs {b!r} (|Δ| {dev:.4f} > {tol:.4f})")
            else:
                worst[c] = max(worst.get(c, 0.0), dev), tol
    if diffs:
        return "DIFFERENT", diffs
    if worst:
        return "within tolerance", [f"{c} |Δ| ≤ {d:.4f} (allowed {t:.4f})"
                                    for c, (d, t) in worst.items()]  # fmt: skip
    return "identical", []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("new", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--ref-heading", help="use the first table under the heading containing this")
    ap.add_argument("--after", help="search for --ref-heading after the line containing this")
    ap.add_argument("--n-normal", type=float)
    ap.add_argument("--n-defect", type=float)
    ap.add_argument("--n-point", type=float)
    args = ap.parse_args(argv)
    label = f"{args.new.name} vs {args.ref}" + (f' "{args.ref_heading}"' if args.ref_heading
                                                 else "")  # fmt: skip
    try:
        new = read_table(args.new)
        ref = read_table(args.ref, args.ref_heading, args.after)
        counts = seeds_counts(args.new) if new.markdown else {}
        for k in ("n_normal", "n_defect", "n_point"):
            if getattr(args, k) is not None:
                counts[k] = getattr(args, k)
        verdict, notes = compare(new, ref, counts)
    except TableError as e:
        print(f"{label}: ERROR ({e})")
        return 2
    print(f"{label}: {verdict}" + (f" ({'; '.join(notes)})" if notes else ""))
    return 1 if verdict == "DIFFERENT" else 0


if __name__ == "__main__":
    sys.exit(main())
