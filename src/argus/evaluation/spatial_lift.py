"""Spatial lift (task P4.5, optional): does the heatmap point at the real defect beyond chance?

Deng's paired-minus-crossed test, on the defect test images of one run:

- each heatmap is average-pooled to the patch grid (``cell`` px, 28 x 28 for patchcore) and
  its **max cell** is the alarm location;
- each mask is pooled to the same grid (a cell is defective if any pixel is) and dilated by
  one cell, so a hit on the defect's border counts;
- ``A[i, j] = 1`` if image i raises an alarm (score > tau) **and** its max cell lies in
  image j's dilated mask: the alarm-and-overlap matrix;
- **paired** = mean of the diagonal (own mask), **crossed** = mean off the diagonal (another
  image's mask: what chance placement gives), **lift** = paired - crossed.

Uncertainty: a paired-image bootstrap CI for the lift (images resampled, crossed over pairs of
distinct originals) and a one-sided permutation test (masks shuffled across images) for
paired > crossed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import binary_dilation

from argus.calibration.tolerance import load_threshold
from argus.data.transforms import load_mask, mask_transform
from argus.evaluation.report import find_runs, sort_settings, summarise

CELL = 8  # patchcore's feature stride: 224 px -> 28 x 28 cells


@dataclass(frozen=True)
class Lift:
    paired: float
    crossed: float
    lift: float
    ci: tuple[float, float]  # bootstrap 95% for lift
    p_value: float  # one-sided permutation test, paired > chance
    n: int


def _pool(a: np.ndarray, cell: int, how) -> np.ndarray:
    h, w = a.shape[0] // cell, a.shape[1] // cell
    return how(a[: h * cell, : w * cell].reshape(h, cell, w, cell), axis=(1, 3))


def overlap_matrix(heatmaps, masks, alarms, cell: int = CELL) -> np.ndarray:
    """A[i, j]: image i alarms and its max cell is in image j's dilated mask."""
    peaks = []
    for hm in heatmaps:
        pooled = _pool(np.asarray(hm, np.float32), cell, np.mean)
        peaks.append(np.unravel_index(np.argmax(pooled), pooled.shape))
    grids = [
        binary_dilation(_pool(np.asarray(m, bool), cell, np.any), np.ones((3, 3), bool))
        for m in masks
    ]
    hit = np.array([[g[r, c] for g in grids] for r, c in peaks], dtype=bool)
    return hit & np.asarray(alarms, bool)[:, None]


def _rates(a: np.ndarray) -> tuple[float, float]:
    n = len(a)
    paired = np.trace(a) / n
    crossed = (a.sum() - np.trace(a)) / (n * (n - 1))
    return float(paired), float(crossed)


def lift_test(a: np.ndarray, n_boot: int = 5000, n_perm: int = 5000, seed: int = 0) -> Lift:
    a = np.asarray(a, dtype=float)
    n = len(a)
    if n < 2:
        raise ValueError("spatial lift needs at least two defect images")
    paired, crossed = _rates(a)
    rng = np.random.default_rng(seed)

    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = a[np.ix_(idx, idx)]
        distinct = idx[:, None] != idx[None, :]  # crossed pairs must be different originals
        boots[b] = sub.diagonal().mean() - (sub[distinct].mean() if distinct.any() else 0.0)
    ci = tuple(float(q) for q in np.quantile(boots, [0.025, 0.975]))

    perm = np.array([a[np.arange(n), rng.permutation(n)].mean() for _ in range(n_perm)])
    p_value = float((1 + np.sum(perm >= paired)) / (1 + n_perm))
    return Lift(paired, crossed, paired - crossed, ci, p_value, n)


def run_lift(run_dir: Path, alpha: float, delta: float, data_dir: Path, **kw) -> dict:
    """Spatial lift for one run's defect test images with a mask, at the run's calibrated tau."""
    tau = load_threshold(run_dir, alpha, delta).tau  # test-set lock: before any eval row
    df = pq.read_table(
        run_dir / "scores.parquet", filters=[("role", "==", "test"), ("label", "==", 1)]
    ).to_pandas()
    df = df[df.mask_path != ""]
    info = json.loads((run_dir / "run.json").read_text())
    to_mask = mask_transform(info["preprocess"])
    heatmaps = [np.load(run_dir / p) for p in df.heatmap_path]
    masks = [to_mask(load_mask(data_dir, p)) for p in df.mask_path]
    res = lift_test(overlap_matrix(heatmaps, masks, df.score.to_numpy() > tau), **kw)
    return {
        "setting": info["setting"],
        "seed": info["seed"],
        "tau": tau,
        "n": res.n,
        "paired": res.paired,
        "crossed": res.crossed,
        "lift": res.lift,
        "lift_ci_low": res.ci[0],
        "lift_ci_high": res.ci[1],
        "p_value": res.p_value,
    }


def build_lift_table(
    artifacts: Path, dataset: str, category: str, alpha: float, delta: float, data_dir: Path
) -> Path:
    """results/{dataset}/{category}/spatial_lift_alpha{a}{,_seeds}.csv: one row per setting."""
    runs = find_runs(artifacts, dataset, category)
    if not runs:
        raise FileNotFoundError(f"no runs for {dataset}/{category} under {artifacts}")
    per_seed = sort_settings(
        pd.DataFrame([run_lift(r, alpha, delta, data_dir) for r in runs]), ["setting", "seed"]
    )
    summary = summarise(per_seed, metrics=("paired", "crossed", "lift", "p_value"), costs=())
    out = artifacts / "results" / dataset / category
    out.mkdir(parents=True, exist_ok=True)
    stem = f"spatial_lift_alpha{alpha:g}"
    per_seed.to_csv(out / f"{stem}_seeds.csv", index=False)
    summary.to_csv(out / f"{stem}.csv", index=False)
    return out / f"{stem}.csv"
