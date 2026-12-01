"""Check the report's number register against its sources and its prose (5.1; 5.6's start).

    python scripts/check_report_numbers.py docs/report/numbers_5.1.csv [--root REPO]

The register is a CSV with columns ``id, file, text_as_written, value, source, locator, note``
(see docs/report/README.md, "Shared rules"). Paths are relative to the repo root.

1. **CSV-sourced rows** (``source`` ends in ``.csv`` and ``locator`` starts with ``row:``) are
   checked: the locator selects the cell,
   it is rounded the way ``text_as_written`` is written (its decimals; ``%`` or ``scale: 100``
   multiply by 100) and compared. Locator grammar::

       row: col=value&col=value; column: name[; agg: min|max|mean|sum|count|absmax][; scale: k]

   ``row: all`` matches every row. Without ``agg`` exactly one row must match. ``count``
   counts the matching rows (``column`` is then optional).
2. Every register row's ``text_as_written`` must occur in its ``file``.
3. **Unregistered numbers:** every numeric token in each registered file must be the
   ``text_as_written`` of some row for that file. Ignored: headings, list numbers, figure,
   table, equation and section numbers, dates, years, seeds, arXiv ids, numbers inside names
   (``m100``, ``LSM_2``, ``WRN-50``, ``A3.4``), inline code, ``$…$`` math, links and HTML
   comments.
4. Other rows (any other source, or a CSV with a human locator, such as a difference of two
   cells) are printed as "check by hand".

Exits 1 on any mismatch, unmatched locator, missing text or unregistered number.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ("id", "file", "text_as_written", "value", "source", "locator", "note")
AGGS = ("min", "max", "mean", "sum", "count", "absmax")
MINUS = "−"  # U+2212, the minus sign the prose uses

# A number as prose writes it: optional sign, digits with thousands commas, decimals, percent.
NUMBER = re.compile(
    r"(?<![\w.\-−+])"  # not inside a name (m100, LSM_2, WRN-50, A3.4) or another number
    r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
    r"(?!\w|[.,]\d)"  # nor stop inside one (2.5x, 1,2003)
)
STRIP = [
    re.compile(r"`[^`]*`"),  # inline code
    re.compile(r"\$\$.*?\$\$"),  # display math on one line
    re.compile(r"\$[^$]*\$"),  # math
    re.compile(r"<!--.*?-->"),  # comments
    re.compile(r"\]\([^)]*\)"),  # link targets
    re.compile(r"https?://\S+"),  # bare URLs
    re.compile(r"arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?", re.I),
    re.compile(
        r"\b(?:Figure|Fig\.|Table|Tables|Eq\.|Eqs\.|Section|Sections|§|rule|rules|"
        r"step|Step|D)\s*\d+(?:\.\d+)*(?:\s*[–-]\s*\d+(?:\.\d+)*)?"
    ),
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),  # dates
    re.compile(r"\b(?:19|20)\d{2}\b(?![,.]\d)"),  # years
    re.compile(r"\b2026080[1-3]\b"),  # seeds
    re.compile(r"\bseeds? 0?[1-3](?:\s*(?:,|and|–|-)\s*0?[1-3])*\b"),  # "seed 01", "seeds 1–3"
]
LIST_ITEM = re.compile(r"^\s*(?:\d+\.|[-*])\s+")


@dataclass
class Row:
    id: str
    file: str
    text: str
    value: str
    source: str
    locator: str
    note: str


class RegisterError(ValueError):
    pass


def read_register(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise RegisterError(f"{path}: columns must be {', '.join(COLUMNS)}")
        rows = [Row(r["id"], r["file"], r["text_as_written"], r["value"], r["source"],
                    r["locator"], r["note"]) for r in reader]  # fmt: skip
    ids = [r.id for r in rows]
    if dup := sorted({i for i in ids if ids.count(i) > 1}):
        raise RegisterError(f"{path}: duplicate ids {', '.join(dup)}")
    return rows


def parse_number(text: str) -> tuple[float, int, bool]:
    """'−0.021' -> (-0.021, 3, False); '7.2%' -> (7.2, 1, True); '1,200' -> (1200, 0, False)."""
    t = text.strip().replace(MINUS, "-").replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    if not re.fullmatch(r"[+\-]?\d+(?:\.\d+)?", t):
        raise RegisterError(f"text_as_written {text!r} is not a single number")
    decimals = len(t.split(".")[1]) if "." in t else 0
    return float(t), decimals, pct


def parse_locator(locator: str) -> dict:
    parts = {}
    for piece in locator.split(";"):
        if not piece.strip():
            continue
        key, sep, val = piece.partition(":")
        if not sep:
            raise RegisterError(f"locator part {piece!r} has no 'key:'")
        parts[key.strip()] = val.strip()
    if "row" not in parts:
        raise RegisterError(f"locator {locator!r} has no 'row:'")
    if "column" not in parts and parts.get("agg") != "count":
        raise RegisterError(f"locator {locator!r} has no 'column:'")
    if parts.get("agg") and parts["agg"] not in AGGS:
        raise RegisterError(f"agg must be one of {AGGS}, got {parts['agg']!r}")
    return parts


def _same(cell: str, want: str) -> bool:
    if cell == want:
        return True
    try:
        return float(cell) == float(want)
    except ValueError:
        return False


def cell_value(path: Path, locator: str) -> float:
    loc = parse_locator(locator)
    with path.open(newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    if loc["row"] == "all":
        conds = []
    else:
        conds = [c.partition("=")[::2] for c in loc["row"].split("&")]
        if any(not k for k, _ in conds):
            raise RegisterError(f"bad row filter {loc['row']!r}")
    header = table[0].keys() if table else ()
    for k, _ in conds:
        if k not in header:
            raise RegisterError(f"{path}: no column {k!r}")
    hits = [r for r in table if all(_same(r[k], v) for k, v in conds)]
    agg = loc.get("agg")
    if agg == "count":
        return float(len(hits))
    col = loc["column"]
    if col not in header:
        raise RegisterError(f"{path}: no column {col!r}")
    if not hits:
        raise RegisterError(f"{path}: no row matches {loc['row']!r}")
    if not agg and len(hits) != 1:
        raise RegisterError(f"{path}: {len(hits)} rows match {loc['row']!r}; add agg")
    vals = []
    for r in hits:
        try:
            vals.append(float(r[col]))
        except ValueError as e:
            raise RegisterError(f"{path}: {col}={r[col]!r} is not a number") from e
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        raise RegisterError(f"{path}: {col} is NaN in every matching row")
    v = {None: vals[0], "min": min(vals), "max": max(vals), "sum": sum(vals),
         "mean": sum(vals) / len(vals), "absmax": max(abs(x) for x in vals)}[agg]  # fmt: skip
    return v * float(loc.get("scale", 1))


def _fmt(x: float, decimals: int) -> str:
    s = f"{x:.{decimals}f}"
    return s.lstrip("-") if float(s) == 0 else s


def check_csv_row(row: Row, root: Path) -> str | None:
    """None if the cell rounds to the text, else a message."""
    want, decimals, pct = parse_number(row.text)
    got = cell_value(root / row.source, row.locator)
    if pct and "scale" not in parse_locator(row.locator):
        got *= 100
    if _fmt(got, decimals) != _fmt(want, decimals):
        return f"{row.id}: text {row.text!r} but {row.source} gives {got!r} ({_fmt(got, decimals)})"
    return None


def prose_numbers(text: str) -> list[str]:
    """Numeric tokens of a Markdown file that must be registered."""
    out = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped == "$$":  # code fence or display-math block
            in_fence = not in_fence
            continue
        if in_fence or line.lstrip().startswith("#"):
            continue
        line = LIST_ITEM.sub("", line)
        for pat in STRIP:
            line = pat.sub(" ", line)
        out += [m.group(0) for m in NUMBER.finditer(line)]
    return out


def _norm(token: str) -> str:
    return token.strip().replace(MINUS, "-")


def check(register: Path, root: Path, echo=print) -> int:
    rows = read_register(register)
    errors: list[str] = []
    verified = by_hand = 0
    texts: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        path = root / row.file
        if not path.is_file():
            errors.append(f"{row.id}: no file {row.file}")
            continue
        if row.text not in path.read_text(encoding="utf-8"):
            errors.append(f"{row.id}: {row.text!r} does not occur in {row.file}")
        texts[row.file].add(_norm(row.text))
        if row.source.endswith(".csv") and row.locator.lstrip().startswith("row:"):
            try:
                msg = check_csv_row(row, root)
            except (RegisterError, OSError) as e:
                msg = f"{row.id}: {e}"
            if msg:
                errors.append(msg)
            else:
                verified += 1
        else:
            by_hand += 1
            echo(f"check by hand  {row.id}: {row.text!r} in {row.file} <- {row.source} "
                 f"({row.locator})")  # fmt: skip
    unregistered = 0
    for file, known in sorted(texts.items()):
        seen = set()
        for tok in prose_numbers((root / file).read_text(encoding="utf-8")):
            if _norm(tok) not in known and tok not in seen:
                errors.append(f"unregistered in {file}: {tok}")
                unregistered += 1
                seen.add(tok)
    for e in errors:
        echo(f"FAIL  {e}")
    echo(f"{len(rows)} rows: {verified} CSV cells verified, {by_hand} to check by hand, "
         f"{unregistered} unregistered numbers, {len(errors)} problems")  # fmt: skip
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("register", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    try:
        return check(args.register, args.root)
    except RegisterError as e:
        print(f"FAIL  {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
