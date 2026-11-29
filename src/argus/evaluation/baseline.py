"""Paper-comparison baseline table (A2.7), kept apart from the study (protocol rule 6).

Reads the baseline's C2 runs under ``{artifacts}/baseline/scores/mvtec_ad/{category}/{setting}/
seed{n}`` (``argus run configs/experiments/baseline.yaml``: every ``train/good`` image as
support, the original test set as ``test``). Each folder must pass ``check_run``. Only ``test``
rows exist and only they are read; there is no calibration and no threshold.

Metrics, as the official PatchCore code defines them:
- image AUROC over the test rows (``instance_auroc``);
- pixel AUROC and PRO (fpr_limit 0.3, MVTec reference) over **all** test images, good images with
  all-False masks (``full_pixel_auroc``, ``full_pro``);
- the same over the **defect images only** (``anomaly_pixel_auroc``, ``anomaly_pro``).

Masks go through ``report._pixel_pairs`` (the run's preset, nearest resampling), so the mask
transform is the study's. Writes ``{baseline root}/results/baseline.csv`` (per run),
``baseline_summary.csv`` (mean and min-max over seeds) and ``baseline.md`` (the comparison with
``REFERENCES``). ``report.find_runs`` only reads ``{artifacts}/scores``, so these runs can never
enter a study table.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from argus.evaluation.image_metrics import image_auroc
from argus.evaluation.pixel_metrics import pixel_metrics
from argus.evaluation.report import _pixel_pairs, sort_settings, summarise
from argus.evaluation.schema_check import assert_valid
from argus.pipeline.c2 import _artifacts_env

DATASET = "mvtec_ad"
METRICS = ("image_auroc", "pixel_auroc", "pro", "anomaly_pixel_auroc", "anomaly_pro")
PASS_POINTS = 0.01  # D6: |ours m10 seed mean - official instance_auroc| <= 1 point
CHECK_SETTING = "m10"

# Published numbers, quoted exactly. Fractions, not percent.
REFERENCES = {
    "official": {
        "label": "Official PatchCore WR50, 10%",
        "source": (
            "amazon-science/patchcore-inspection @ fcaa92f124fb1ad74a7acf56726decd4b27cbcad, "
            "models/IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1/results.csv (WRN-50, 224 px, "
            "10% coreset, k = 1)"
        ),
        "note": (
            "The code at this commit computes no PRO, so the CSV's PRO columns come from an "
            "evaluation we cannot see."
        ),
        # columns: instance_auroc, full_pixel_auroc, full_pro, anomaly_pixel_auroc, anomaly_pro
        "hazelnut": {
            "image_auroc": 1.0,
            "pixel_auroc": 0.9867676762233913,
            "pro": 0.5911486222410235,
            "anomaly_pixel_auroc": 0.9791327049909109,
            "anomaly_pro": 0.9289478349501797,
        },
        "screw": {
            "image_auroc": 0.9877023980323837,
            "pixel_auroc": 0.9952476956786683,
            "pro": 0.7325659745521161,
            "anomaly_pixel_auroc": 0.9938280159080853,
            "anomaly_pro": 0.9849626548599879,
        },
    },
    "patchcore_paper": {
        "label": "PatchCore paper, PatchCore-10%, mean of 15 classes",
        "source": (
            "Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022, "
            "Table 5 (image AUROC, pixel AUROC, PRO); per-class numbers are in the supplement"
        ),
        "mean": {"image_auroc": 0.990, "pixel_auroc": 0.981, "anomaly_pro": 0.935},
    },
    "aso": {
        "label": "ASO paper, 10% baseline, WRN-101",
        "source": (
            "Kamiya, Yamashita and Hotta, ASO PatchCore, VISAPP 2026, Table 1 (10%-sampling "
            "PatchCore baseline, WideResNet-101, mean of 10 trials)"
        ),
        "hazelnut": {"image_auroc": 1.000, "pixel_auroc": 0.988, "anomaly_pro": 0.981},
        "screw": {"image_auroc": 0.987, "pixel_auroc": 0.994, "anomaly_pro": 0.992},
    },
}
PUBLISHED_PRO_NOTE = (
    "The papers report one PRO without saying which images it covers. The official README's "
    "mean PRO (94.4) is the CSV's `anomaly_pro` mean, so a published PRO is shown in the "
    "defect-images column."
)


def baseline_root(artifacts: Path, root: str = "baseline") -> Path:
    return Path(artifacts) / root


def find_baseline_runs(root: Path, category: str, dataset: str = DATASET) -> list[Path]:
    return sorted((Path(root) / "scores" / dataset / category).glob("*/seed*/"))


def evaluate_run(run_dir: Path, root: Path, data_dir: Path) -> dict:
    """The five metrics of one baseline run. Raises SchemaError if it fails ``check_run``."""
    with _artifacts_env(root):  # split_manifest resolves against the baseline root
        assert_valid(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    test = pq.read_table(run_dir / "scores.parquet", filters=[("role", "==", "test")]).to_pandas()
    preset = info["preprocess"]
    pixel, pro = pixel_metrics(_pixel_pairs(run_dir, test, data_dir, preset))
    defects = test[test.label == 1]
    a_pixel, a_pro = pixel_metrics(_pixel_pairs(run_dir, defects, data_dir, preset))
    return {
        "category": info["category"],
        "setting": info["setting"],
        "seed": info["seed"],
        "test_images": len(test),
        "defect_images": len(defects),
        "coreset_size": info["coreset_size"],
        "image_auroc": image_auroc(test.score, test.label),
        "pixel_auroc": pixel,
        "pro": pro,
        "anomaly_pixel_auroc": a_pixel,
        "anomaly_pro": a_pro,
    }


def verdict(category: str, summary: pd.DataFrame) -> tuple[str, float]:
    """("PASS" or "EXPLAIN", ours m10 seed mean - official image AUROC); ("n/a", nan) when
    there is no m10 run or no official number."""
    ref = REFERENCES["official"].get(category)
    row = summary[(summary.category == category) & (summary.setting == CHECK_SETTING)]
    if ref is None or row.empty:
        return "n/a", math.nan
    delta = float(row.image_auroc.iloc[0]) - ref["image_auroc"]
    return ("PASS" if abs(delta) <= PASS_POINTS + 1e-12 else "EXPLAIN"), delta


def _f(x) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def _ours(r) -> list[str]:
    cells = []
    for m in METRICS:
        text = _f(r[m])
        if r["seeds"] > 1:
            text += f" ({_f(r[f'{m}_min'])}–{_f(r[f'{m}_max'])})"
        cells.append(text)
    return cells


def to_markdown(summary: pd.DataFrame, categories: list[str]) -> str:
    cols = ["Source", "Image AUROC", "Δ image vs official", "Pixel AUROC, all test images",
            "PRO, all test images", "Pixel AUROC, defect images", "PRO, defect images"]  # fmt: skip
    lines = ["# Baseline check (A2.7): not part of the study (protocol rule 6)", ""]
    for cat in categories:
        rows = summary[summary.category == cat]
        rows = rows.iloc[(rows.setting != CHECK_SETTING).argsort(kind="stable")]  # m10 first
        official = REFERENCES["official"].get(cat)
        lines += [f"## {DATASET} / {cat}", ""]
        if not rows.empty:
            r0 = rows.iloc[0]
            lines += [f"{int(r0.test_images)} test images ({int(r0.defect_images)} defects), "
                      "every `train/good` image as support.", ""]  # fmt: skip
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in rows.iterrows():
            seeds = f"{int(r.seeds)} seed{'s' if r.seeds > 1 else ''}"
            delta = "–"
            if official is not None:
                delta = f"{r.image_auroc - official['image_auroc']:+.4f}"
            label = f"**Ours {r.setting}** ({seeds}, coreset {int(r.coreset_size):,})"
            cells = _ours(r)
            lines.append("| " + " | ".join([label, cells[0], delta, *cells[1:]]) + " |")
        for key in ("official", "aso"):
            ref = REFERENCES[key].get(cat)
            if ref is None:
                continue
            delta = "–"
            vals = [_f(ref.get(m)) for m in METRICS]
            lines.append("| " + " | ".join([REFERENCES[key]["label"], vals[0], delta,
                                            *vals[1:]]) + " |")  # fmt: skip
        paper = REFERENCES["patchcore_paper"]["mean"]
        vals = [_f(paper.get(m)) for m in METRICS]
        lines.append("| " + " | ".join([REFERENCES["patchcore_paper"]["label"], vals[0], "–",
                                        *vals[1:]]) + " |")  # fmt: skip
        status, delta = verdict(cat, summary)
        if status != "n/a":
            lines += ["", f"**{status}**: ours {CHECK_SETTING} seed mean − official image AUROC "
                          f"= {delta:+.4f} ({100 * delta:+.2f} points; the pass band is "
                          f"±{100 * PASS_POINTS:g} point)."]  # fmt: skip
        lines.append("")
    lines += [
        "Ours: mean over seeds, (min–max) when there is more than one. Pixel metrics use the "
        "float16 heatmaps the C2 folders store; PRO is integrated to FPR 0.3 (MVTec reference).",
        "",
        "Sources:",
        *[f"- {REFERENCES[k]['label']}: {REFERENCES[k]['source']}." for k in REFERENCES],
        "",
        f"PRO is indicative only. {REFERENCES['official']['note']} {PUBLISHED_PRO_NOTE}",
        "",
    ]
    return "\n".join(lines)


def build_baseline_report(
    artifacts: Path, categories: list[str], data_dir: Path, *, root: str = "baseline"
) -> Path:
    """Write baseline.csv, baseline_summary.csv and baseline.md; return the .md path.
    Raises FileNotFoundError if a category has no runs, SchemaError if a folder fails C2."""
    base = baseline_root(artifacts, root)
    results = []
    for cat in categories:
        runs = find_baseline_runs(base, cat)
        if not runs:
            raise FileNotFoundError(f"no baseline runs under {base / 'scores' / DATASET / cat}")
        results += [evaluate_run(run, base, data_dir) for run in runs]
    per_run = sort_settings(pd.DataFrame(results), ["category", "setting", "seed"])
    summary = summarise(per_run, keys=("category", "setting"), metrics=METRICS, costs=())
    first = per_run.groupby(["category", "setting"], sort=False)[
        ["test_images", "defect_images", "coreset_size"]].first().reset_index()  # fmt: skip
    summary = summary.merge(first, on=["category", "setting"])
    summary = sort_settings(summary, ["category", "setting"])
    status = [verdict(c, summary) for c in summary.category]
    summary["official_image_auroc"] = [
        REFERENCES["official"].get(c, {}).get("image_auroc", math.nan) for c in summary.category
    ]
    summary["verdict"] = [s if st == CHECK_SETTING else "" for (s, _), st in
                          zip(status, summary.setting, strict=True)]  # fmt: skip
    out = base / "results"
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / "baseline.csv", index=False)
    summary.to_csv(out / "baseline_summary.csv", index=False)
    (out / "baseline.md").write_text(to_markdown(summary, list(categories)))
    return out / "baseline.md"
