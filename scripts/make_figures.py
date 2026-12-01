"""Every write-up figure from the saved result tables (task P4.2), PNG + SVG in docs/figures/.

    python scripts/make_figures.py [--artifacts artifacts] [--out docs/figures]

Reads only what P2.2, P4.1 and A2.2 saved; it never computes a metric:
- results/{dataset}/{category}/memory_sweep_alpha{a}.csv -> memory_{dataset}_{category}_alpha{a}:
  FPR (with the target), recall and image AUROC per memory setting, seed min-max as error bars,
  so a flat AUROC next to a moving FPR or recall is visible in one figure;
- results/stress/{dataset}/{category}/stress_alpha{a}.csv -> stress_{dataset}_{category}_alpha{a}:
  FPR at the clean tau against severity, one panel per perturbation, one line per setting;
- banks/{dataset}/{category}/aso/seed{n}/aso_curve.{csv,json} -> aso_{dataset}_{category}:
  ASO's d(k) curve per seed with the chosen k* marked.
- results/{dataset}/memory_sweep_pooled_alpha{a}.csv (A3.4) -> memory_{dataset}_pooled_alpha{a};
- results/review_zone/{dataset}/review_zone_alpha{a}.csv (A4.2) -> review_{dataset}_alpha{a}:
  missed defects caught against good parts sent to review, one line per setting, r = 1 -> 3.
A figure whose table is missing is skipped.
Needs matplotlib (pip install -e '.[figures]').
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["m100", "m10", "m1", "aso"]
LABELS = {"m100": "100%", "m10": "10%", "m1": "1%", "aso": "ASO"}
COLOURS = {"m100": "#1f4e79", "m10": "#2e86c1", "m1": "#e67e22", "aso": "#27ae60"}
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "argus",
    }  # stable SVG ids: reruns give identical files
)


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    fig.tight_layout()
    for p in paths:
        fig.savefig(p, metadata={"Date": None} if p.suffix == ".svg" else None)
    plt.close(fig)
    return paths


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.setting.isin(ORDER)].copy()
    df["_o"] = df.setting.map(ORDER.index)
    return df.sort_values("_o")


def memory_figure(csv: Path, out: Path) -> list[Path]:
    pooled = "pooled" in csv.name
    dataset, category = (csv.parts[-2], "pooled") if pooled else (csv.parts[-3], csv.parts[-2])
    alpha = float(re.search(r"alpha([\d.]+)\.csv$", csv.name).group(1))
    df = _ordered(pd.read_csv(csv))
    x = range(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, m, title in zip(
        axes, ("fpr", "recall", "image_auroc"), ("FPR", "Recall", "Image AUROC"), strict=True
    ):
        y = df[m]
        err = [(y - df[f"{m}_min"]).clip(lower=0), (df[f"{m}_max"] - y).clip(lower=0)]
        ax.errorbar(x, y, yerr=err, fmt="o-", color="#333", capsize=3, lw=1)
        ax.set_xticks(list(x), [LABELS[s] for s in df.setting])
        ax.set_title(title)
        ax.set_xlabel("memory")
        if m == "fpr":
            ax.axhline(alpha, ls="--", color="#c0392b", lw=1, label=f"target {alpha:g}")
            ax.legend(frameon=False)
    # Recall and AUROC on one scale, so a flat AUROC next to a moving recall reads as such.
    lo = min(df.recall_min.min(), df.image_auroc_min.min())
    for ax in axes[1:]:
        ax.set_ylim(max(0.0, lo - 0.05), 1.01)
    fig.suptitle(f"{dataset} / {category}: calibrated at FPR {alpha:g} (mean, seed min-max)")
    return _save(fig, out, f"memory_{dataset}_{category}_alpha{alpha:g}")


def stress_figure(csv: Path, out: Path) -> list[Path]:
    dataset, category = csv.parts[-3], csv.parts[-2]
    alpha = float(re.search(r"alpha([\d.]+)\.csv$", csv.name).group(1))
    df = pd.read_csv(csv)
    perts = sorted(df.perturbation.unique())
    fig, axes = plt.subplots(
        1, len(perts), figsize=(2.6 * len(perts), 2.8), squeeze=False, sharey=True
    )
    for ax, p in zip(axes[0], perts, strict=True):
        for s in ORDER:
            g = df[(df.perturbation == p) & (df.setting == s)].sort_values("severity")
            if g.empty:
                continue
            ax.plot(g.severity, g.fpr, "o-", ms=3, lw=1, color=COLOURS[s], label=LABELS[s])
            ax.fill_between(g.severity, g.fpr_min, g.fpr_max, color=COLOURS[s], alpha=0.15, lw=0)
        ax.axhline(alpha, ls="--", color="#c0392b", lw=1)
        ax.set_title(p)
        ax.set_xlabel("severity (0 = clean)")
    axes[0][0].set_ylabel("FPR at the clean τ")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dataset} / {category}: stress, target {alpha:g} (dashed)")
    return _save(fig, out, f"stress_{dataset}_{category}_alpha{alpha:g}")


def review_figure(csv: Path, out: Path) -> list[Path]:
    """A4.2's trade-off: misses caught against good parts sent to review, r = 1 -> 3."""
    dataset = csv.parts[-2]
    alpha = float(re.search(r"alpha([\d.]+)\.csv$", csv.name).group(1))
    df = pd.read_csv(csv)
    cats = [c for c in dict.fromkeys(df.category) if c != "pooled"]
    cats += ["pooled"] if "pooled" in set(df.category) else []
    fig, axes = plt.subplots(1, len(cats), figsize=(3 * len(cats), 3), squeeze=False, sharey=True)
    for ax, cat in zip(axes[0], cats, strict=True):
        for s in ORDER:
            g = df[(df.category == cat) & (df.setting == s)].sort_values("ratio")
            if g.empty:
                continue
            ax.plot(100 * g.normal_review_rate, 100 * g.misses_caught, "o-", ms=3, lw=1,
                    color=COLOURS[s], label=LABELS[s])  # fmt: skip
        ax.set_title(cat)
        ax.set_xlabel("good parts sent to review (%)")
    axes[0][0].set_ylabel("missed defects caught by review (%)")
    # No point where a setting had no misses to catch (misses_caught undefined): nothing to show.
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dataset}: review band r = 1, 1.5, 2, 3 (left to right), target {alpha:g}")
    return _save(fig, out, f"review_{dataset}_alpha{alpha:g}")


def aso_figure(category_dir: Path, out: Path) -> list[Path]:
    dataset, category = category_dir.parts[-2], category_dir.parts[-1]
    seeds = sorted((category_dir / "aso").glob("seed*/aso_curve.csv"))
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for csv in seeds:
        curve = pd.read_csv(csv, usecols=["k", "d"])
        k = json.loads(csv.with_suffix(".json").read_text())["k"]
        (line,) = ax.plot(curve.k, curve.d, lw=1, label=csv.parent.name)
        ax.axvline(k, color=line.get_color(), ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("coreset size k")
    ax.set_ylabel("d(k)")
    ax.set_title(f"{dataset} / {category}: ASO curve, k* dotted")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out, f"aso_{dataset}_{category}")


def make_figures(artifacts: Path, out: Path) -> list[Path]:
    made = []
    results = artifacts / "results"
    for csv in sorted(results.glob("*/*/memory_sweep_alpha*.csv")):
        if re.search(r"alpha[\d.]+\.csv$", csv.name):
            made += memory_figure(csv, out)
    for csv in sorted(results.glob("*/memory_sweep_pooled_alpha*.csv")):
        if re.search(r"alpha[\d.]+\.csv$", csv.name):
            made += memory_figure(csv, out)
    for csv in sorted(results.glob("review_zone/*/review_zone_alpha*.csv")):
        if re.search(r"alpha[\d.]+\.csv$", csv.name):
            made += review_figure(csv, out)
    for csv in sorted(results.glob("stress/*/*/stress_alpha*.csv")):
        if re.search(r"alpha[\d.]+\.csv$", csv.name):
            made += stress_figure(csv, out)
    for cat in sorted({p.parents[2] for p in artifacts.glob("banks/*/*/aso/seed*/aso_curve.csv")}):
        made += aso_figure(cat, out)
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args(argv)
    made = make_figures(args.artifacts, args.out)
    print(f"{len(made)} files in {args.out}" if made else "no result tables, no figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
