"""ISP-AD reproduction of Deng's PatchCore row (task A3.2): ``argus deng-report``.

Reads ``results/isp_ad/{modality}/memory_sweep_alpha0.1_seeds.csv`` (written by ``argus
report``), keeps the ``m100`` rows, and sets them beside Deng, arXiv:2608.15090, Table 2
(PatchCore, alpha 0.10, delta 0.05). The pass rule (A3.2's D4) was fixed before any number was
seen:

- **AUROC:** PASS when |our three-seed mean - Deng| <= 0.03, else EXPLAIN. The Hanley-McNeil
  standard error at our mean AUROC and our normal / defect counts is shown beside each delta.
- **FPR:** PASS when Deng's FPR lies inside our envelope of per-seed Wilson intervals and our
  mean FPR is <= 10% (the target), else EXPLAIN.
- **Point recall:** descriptive only (pooled flagged / n over seeds, as Deng reports it).

Writes ``results/isp_ad/deng_reproduction.{csv,md}``. Every one of Deng's values below carries
its source; nothing in the table is hand-typed.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ALPHA = 0.10
SETTING = "m100"
AUROC_TOL = 0.03
DENG_SOURCE = "Deng, arXiv:2608.15090, Table 2"
# PatchCore rows; recall is alarm recall on point defects pooled over Deng's three seeds.
DENG_TABLE2 = {
    "LSM_2": {"image_auroc": 0.893, "fpr": 0.067, "flagged_point": 26, "n_point": 99},
    "LSM_1": {"image_auroc": 0.752, "fpr": 0.065, "flagged_point": 18, "n_point": 138},
    "ASM": {"image_auroc": 0.860, "fpr": 0.068, "flagged_point": 43, "n_point": 123},
}
MODALITIES = tuple(DENG_TABLE2)  # Deng's order
NEEDED = ("seed", "setting", "image_auroc", "fpr", "fpr_ci_low", "fpr_ci_high", "recall",
          "recall_point", "n_point", "flagged_point", "n_normal", "n_defect")  # fmt: skip


def hanley_mcneil_se(auroc: float, n_normal: int, n_defect: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUROC from n_normal and n_defect images."""
    a = auroc
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = a * (1 - a) + (n_defect - 1) * (q1 - a * a) + (n_normal - 1) * (q2 - a * a)
    return math.sqrt(var / (n_normal * n_defect))


def seeds_table(artifacts: Path, modality: str) -> pd.DataFrame:
    """The m100 rows of one modality's alpha-0.1 per-seed table; refuses anything else."""
    path = artifacts / "results" / "isp_ad" / modality / f"memory_sweep_alpha{ALPHA:g}_seeds.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing; run `argus report` for {modality} first")
    df = pd.read_csv(path)
    if missing := [c for c in NEEDED if c not in df.columns]:
        raise ValueError(f"{path}: lacks columns {missing}")
    rows = df[df.setting == SETTING]
    if rows.empty or rows.seed.duplicated().any():
        raise ValueError(f"{path}: needs exactly one {SETTING} row per seed, got "
                         f"{sorted(rows.seed.tolist())}")  # fmt: skip
    if rows.recall_point.isna().any() or rows.n_point.isna().any():
        raise ValueError(f"{path}: no point-defect recall; ISP-AD runs must have points rows")
    for col in ("n_normal", "n_defect"):
        if rows[col].nunique() != 1:
            raise ValueError(f"{path}: {col} differs across seeds {rows[col].tolist()}")
    return rows.sort_values("seed").reset_index(drop=True)


def compare(rows: pd.DataFrame, modality: str) -> dict:
    """One output row: our m100 numbers, Deng's, and the D4 verdicts."""
    deng = DENG_TABLE2[modality]
    auroc = rows.image_auroc.mean()
    n_normal, n_defect = int(rows.n_normal.iloc[0]), int(rows.n_defect.iloc[0])
    lo, hi = rows.fpr_ci_low.min(), rows.fpr_ci_high.max()
    inside = bool(lo <= deng["fpr"] <= hi)
    flagged, n_point = int(rows.flagged_point.sum()), int(rows.n_point.sum())
    delta = auroc - deng["image_auroc"]
    return {
        "modality": modality,
        "seeds": len(rows),
        "seed_values": " / ".join(str(s) for s in rows.seed),
        "n_normal": n_normal,
        "n_defect": n_defect,
        "image_auroc": auroc,
        "image_auroc_min": rows.image_auroc.min(),
        "image_auroc_max": rows.image_auroc.max(),
        "deng_image_auroc": deng["image_auroc"],
        "delta_auroc": delta,
        "auroc_se": hanley_mcneil_se(auroc, n_normal, n_defect),
        "auroc_verdict": "PASS" if abs(delta) <= AUROC_TOL + 1e-12 else "EXPLAIN",
        "fpr": rows.fpr.mean(),
        "fpr_min": rows.fpr.min(),
        "fpr_max": rows.fpr.max(),
        "fpr_ci_low": lo,
        "fpr_ci_high": hi,
        "deng_fpr": deng["fpr"],
        "deng_fpr_inside": inside,
        "fpr_verdict": "PASS" if inside and rows.fpr.mean() <= ALPHA else "EXPLAIN",
        "recall": rows.recall.mean(),
        "recall_min": rows.recall.min(),
        "recall_max": rows.recall.max(),
        "recall_point": rows.recall_point.mean(),
        "flagged_point": flagged,
        "n_point": n_point,
        "recall_point_pooled": flagged / n_point,
        "deng_flagged_point": deng["flagged_point"],
        "deng_n_point": deng["n_point"],
        "deng_recall_point": deng["flagged_point"] / deng["n_point"],
        "source": DENG_SOURCE,
    }


def _range(r, m: str, pct: bool = False) -> str:
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.3f}")
    return f"{f(r[m])} ({f(r[f'{m}_min'])}–{f(r[f'{m}_max'])})"


def to_markdown(table: pd.DataFrame) -> str:
    cols = ["Modality", "Image AUROC (min–max)", "Deng", "Δ (HM SE)", "AUROC",
            "FPR (min–max)", "Wilson envelope", "Deng", "FPR", "Recall, all defects",
            "Point recall (pooled)", "Deng points"]  # fmt: skip
    lines = [f"## ISP-AD m100 against Deng's PatchCore (α = {ALPHA:g}, δ = 0.05)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]  # fmt: skip
    for _, r in table.iterrows():
        cells = [
            r.modality,
            _range(r, "image_auroc"),
            f"{r.deng_image_auroc:.3f}",
            f"{r.delta_auroc:+.3f} ({r.auroc_se:.3f})",
            r.auroc_verdict,
            _range(r, "fpr", pct=True),
            f"{100 * r.fpr_ci_low:.1f}–{100 * r.fpr_ci_high:.1f}%",
            f"{100 * r.deng_fpr:.1f}%",
            r.fpr_verdict,
            _range(r, "recall", pct=True),
            f"{100 * r.recall_point_pooled:.1f}% ({r.flagged_point}/{r.n_point})",
            f"{100 * r.deng_recall_point:.1f}% ({r.deng_flagged_point}/{r.deng_n_point})",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Ours: `m100`, mean over seeds with (min–max); FPR envelope = lowest and highest bound",
        f"of the per-seed 95% Wilson intervals. Deng: {DENG_SOURCE}, PatchCore rows. Pass rule",
        f"fixed before any number was seen: AUROC PASS when |Δ| ≤ {AUROC_TOL:g} (HM SE =",
        "Hanley–McNeil at our mean AUROC and counts); FPR PASS when Deng's FPR is inside our",
        f"envelope and our mean FPR ≤ {ALPHA:.0%}. Point recall is descriptive: flagged point",
        "defects / point defects, pooled over seeds, as Deng reports it.",
        "",
    ]
    return "\n".join(lines)


def build_deng_report(artifacts: Path, modalities: list[str] | None = None) -> Path:
    """Write results/isp_ad/deng_reproduction.{csv,md}; return the CSV path."""
    mods = list(modalities or MODALITIES)
    if unknown := [m for m in mods if m not in DENG_TABLE2]:
        raise ValueError(f"no Deng row for {unknown}; known: {list(MODALITIES)}")
    table = pd.DataFrame([compare(seeds_table(artifacts, m), m) for m in mods])
    out = artifacts / "results" / "isp_ad"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "deng_reproduction.csv", index=False)
    (out / "deng_reproduction.md").write_text(to_markdown(table))
    return out / "deng_reproduction.csv"
