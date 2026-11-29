"""Human review zone (task A4.1): a band around tau, fitted on calibration scores only.

Rule ``wilks-low-mirror-high-v1``, for a target alpha with tau = ``fit_threshold(calib, alpha,
delta).tau`` and a width ratio r >= 1:

- ``tau_low`` is the Wilks threshold at the looser target r * alpha on the same calib scores
  and delta: the k_low-th smallest calib score, k_low = ``wilks_rank(m, r * alpha, delta)``.
- ``tau_high = tau + (tau - tau_low)``, the lower edge mirrored about tau.
- Verdict (C5): ``good`` if score <= tau_low, ``defect`` if score > tau_high, otherwise
  ``review``. Strict comparisons, as in C4. At r = 1 both edges equal tau: the two-way rule.

Under C4's assumption (calib and new good images are exchangeable draws):

- G1: good images sent straight to ``defect`` are at most alpha of good images, with
  probability >= 1 - delta, because tau_high >= tau.
- G2: good images not auto-accepted (``review`` or ``defect``) are at most r * alpha, with
  probability >= 1 - delta, because tau_low is a Wilks threshold for that target.
- Both together hold with probability >= 1 - 2 * delta (union bound). Nothing is guaranteed
  about defects; A4.2 measures that.

**Only ``calib`` scores may be passed to ``fit_review_zone``** (protocol rule 4). Wilks itself
lives in ``tolerance`` and ``sample_size``; this module never re-implements it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from numpy.typing import ArrayLike

from argus.calibration.tolerance import (
    _run_identity,
    _threshold_path,
    fit_threshold,
    load_threshold,
)
from argus.evaluation.operating_point import _inputs, wilson_interval
from argus.utils.config import REPO_ROOT

RULE = "wilks-low-mirror-high-v1"
SCHEMA_VERSION = 1
REVIEW_CONFIG = REPO_ROOT / "configs" / "experiments" / "review_zone.yaml"
VERDICTS = ("good", "review", "defect")


@dataclass(frozen=True)
class ReviewZone:
    tau_low: float
    tau: float
    tau_high: float
    alpha: float  # target of tau (G1)
    ratio: float  # r; the lower edge is the Wilks threshold at ratio * alpha (G2)
    delta: float
    m: int
    rank: int  # tau's rank, as in Threshold
    rank_low: int  # tau_low's rank
    achieved_confidence: float  # tau's
    achieved_confidence_low: float  # tau_low's, for ratio * alpha
    rule: str = RULE

    @property
    def edges(self) -> tuple[float, float]:
        return (self.tau_low, self.tau_high)

    @property
    def empty(self) -> bool:
        """True when the band holds no score: tau_low == tau == tau_high."""
        return self.tau_low == self.tau_high

    def as_band(self) -> dict:
        """C5's ``review_band``: {"tau_low": ..., "tau_high": ...}."""
        return {"tau_low": self.tau_low, "tau_high": self.tau_high}

    def decide(self, score: float) -> str:
        """``good`` if score <= tau_low, ``defect`` if score > tau_high, else ``review``."""
        s = float(score)
        if not math.isfinite(s):
            raise ValueError(f"score must be finite, got {score}")
        if s <= self.tau_low:
            return "good"
        return "defect" if s > self.tau_high else "review"

    def decisions(self, scores: ArrayLike) -> np.ndarray:
        """``decide`` for every score, as an array of dtype ``<U6``."""
        s = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(s)):
            raise ValueError("every score must be finite")
        out = np.where(s <= self.tau_low, "good", np.where(s > self.tau_high, "defect", "review"))
        return out.astype("<U6")


def fit_review_zone(
    calib_scores: ArrayLike, alpha: float, ratio: float, delta: float = 0.05
) -> ReviewZone:
    """Fit the band on calibration scores only (the module docstring gives the rule).

    Raises ValueError for bad scores (as ``fit_threshold``), ratio < 1 or ratio * alpha >= 1,
    and CalibrationSizeError when tau itself is unsupported for (m, alpha, delta).
    """
    ratio = float(ratio)
    if not (math.isfinite(ratio) and ratio >= 1):
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    t = fit_threshold(calib_scores, alpha, delta)  # validates scores, alpha, delta
    if not ratio * alpha < 1:
        raise ValueError(f"ratio * alpha must be below 1, got {ratio:g} * {alpha:g}")
    low = t if ratio == 1 else fit_threshold(calib_scores, ratio * alpha, delta)
    tau_high = t.tau + (t.tau - low.tau)
    if not math.isfinite(tau_high):
        raise ValueError(f"tau_high overflows: tau={t.tau}, tau_low={low.tau}")
    return ReviewZone(
        tau_low=low.tau,
        tau=t.tau,
        tau_high=tau_high,
        alpha=alpha,
        ratio=ratio,
        delta=delta,
        m=t.m,
        rank=t.rank,
        rank_low=low.rank,
        achieved_confidence=t.achieved_confidence,
        achieved_confidence_low=low.achieved_confidence,
    )


@dataclass(frozen=True)
class BandOutcome:
    """A4.2's measures for one zone on one run's evaluation rows (protocol "Review zone")."""

    n_normal: int
    n_defect: int
    fp: int  # normals with score > tau (false alarms of the two-way rule)
    fn: int  # defects with score <= tau (misses of the two-way rule)
    fp_caught: int  # normals with tau < score <= tau_high
    fn_caught: int  # defects with tau_low < score <= tau
    normals_reviewed: int  # normals with tau_low < score <= tau_high
    defects_reviewed: int  # defects with tau_low < score <= tau_high
    fp_left: int  # normals with score > tau_high
    fn_left: int  # defects with score <= tau_low
    false_alarms_caught: float  # fp_caught / fp
    misses_caught: float  # fn_caught / fn
    errors_caught: float  # (fp_caught + fn_caught) / (fp + fn)
    normal_review_rate: float  # normals_reviewed / n_normal (headline review load)
    normal_review_rate_ci: tuple[float, float]
    defect_review_rate: float  # defects_reviewed / n_defect (headline review load)
    defect_review_rate_ci: tuple[float, float]
    remaining_fpr: float  # fp_left / n_normal
    remaining_fpr_ci: tuple[float, float]
    remaining_miss_rate: float  # fn_left / n_defect
    remaining_miss_rate_ci: tuple[float, float]
    pooled_review_rate: float  # all rows reviewed / all rows; depends on the split's mix
    defect_share: float  # n_defect / all rows, printed beside pooled_review_rate


def _rate(x: int, n: int) -> float:
    return x / n if n else math.nan


def band_outcome(
    scores: ArrayLike, labels: ArrayLike, zone: ReviewZone, ci_level: float = 0.95
) -> BandOutcome:
    """Counts and rates of ``zone`` on evaluation rows (label 0 = normal, 1 = defect).

    The caller passes the same rows as FPR and recall: every label-0 row of ``eval_normal``
    and ``test``, and every label-1 row of ``test``, after ``load_review_zone`` (the lock).
    Rates over fp or fn are ``nan`` when that count is 0; rates over a whole group carry a
    Wilson interval.
    """
    s, y = _inputs(scores, labels)
    normal, defect = s[y == 0], s[y == 1]
    n_normal, n_defect = normal.size, defect.size
    if n_normal == 0 and n_defect == 0:
        raise ValueError("no rows to evaluate")
    lo, tau, hi = zone.tau_low, zone.tau, zone.tau_high
    fp, fn = int(np.sum(normal > tau)), int(np.sum(defect <= tau))
    fp_caught = int(np.sum((normal > tau) & (normal <= hi)))
    fn_caught = int(np.sum((defect > lo) & (defect <= tau)))
    fp_left, fn_left = int(np.sum(normal > hi)), int(np.sum(defect <= lo))
    normals_reviewed = int(np.sum((normal > lo) & (normal <= hi)))
    defects_reviewed = int(np.sum((defect > lo) & (defect <= hi)))
    if fp != fp_caught + fp_left or fn != fn_caught + fn_left:
        raise AssertionError(f"band counts do not add up for {zone}")
    n = n_normal + n_defect

    def ci(x: int, m: int) -> tuple[float, float]:
        return wilson_interval(x, m, ci_level)

    return BandOutcome(
        n_normal=n_normal,
        n_defect=n_defect,
        fp=fp,
        fn=fn,
        fp_caught=fp_caught,
        fn_caught=fn_caught,
        normals_reviewed=normals_reviewed,
        defects_reviewed=defects_reviewed,
        fp_left=fp_left,
        fn_left=fn_left,
        false_alarms_caught=_rate(fp_caught, fp),
        misses_caught=_rate(fn_caught, fn),
        errors_caught=_rate(fp_caught + fn_caught, fp + fn),
        normal_review_rate=_rate(normals_reviewed, n_normal),
        normal_review_rate_ci=ci(normals_reviewed, n_normal),
        defect_review_rate=_rate(defects_reviewed, n_defect),
        defect_review_rate_ci=ci(defects_reviewed, n_defect),
        remaining_fpr=_rate(fp_left, n_normal),
        remaining_fpr_ci=ci(fp_left, n_normal),
        remaining_miss_rate=_rate(fn_left, n_defect),
        remaining_miss_rate_ci=ci(fn_left, n_defect),
        pooled_review_rate=_rate(normals_reviewed + defects_reviewed, n),
        defect_share=_rate(n_defect, n),
    )


def read_calib_scores(run_dir: str | Path) -> np.ndarray:
    """The run's ``calib`` scores; no other row is read (pyarrow filter, as report.calibrate)."""
    table = pq.read_table(
        Path(run_dir) / "scores.parquet", columns=["score"], filters=[("role", "==", "calib")]
    )
    return table.column("score").to_numpy()


def review_zone_path(run_dir: str | Path, alpha: float, ratio: float, delta: float) -> Path:
    return Path(run_dir) / "thresholds" / f"review_alpha{alpha:g}_delta{delta:g}_r{ratio:g}.json"


def save_review_zone(zone: ReviewZone, run_dir: str | Path) -> Path:
    """Write run_dir/thresholds/review_alpha{a:g}_delta{d:g}_r{r:g}.json; return its path."""
    run_dir = Path(run_dir)
    config_hash, digest = _run_identity(run_dir)
    path = review_zone_path(run_dir, zone.alpha, zone.ratio, zone.delta)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema_version": SCHEMA_VERSION, **asdict(zone)}
    body |= {"config_hash": config_hash, "scores_sha256": digest}
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def load_review_zone(
    run_dir: str | Path, alpha: float, ratio: float, delta: float = 0.05
) -> ReviewZone:
    """Read a saved zone. Like ``load_threshold``, it is the test-set lock for A4.2.

    Raises FileNotFoundError if none was fitted, and ValueError if the file is stale, has
    another ``rule`` or ``schema_version``, or its tau differs from the run's C4 threshold
    file for the same (alpha, delta) when that file exists.
    """
    run_dir = Path(run_dir)
    path = review_zone_path(run_dir, alpha, ratio, delta)
    if not path.exists():
        raise FileNotFoundError(
            f"no review zone fitted for alpha={alpha:g}, delta={delta:g}, r={ratio:g}: {path}"
        )
    body = json.loads(path.read_text())
    if body.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported review-zone schema_version in {path}")
    if body.get("rule") != RULE:
        raise ValueError(f"review zone in {path} uses rule {body.get('rule')!r}, not {RULE!r}")
    config_hash, digest = _run_identity(run_dir)
    if body["config_hash"] != config_hash or body["scores_sha256"] != digest:
        raise ValueError(f"stale review zone, the run changed since it was fitted: {path}")
    zone = ReviewZone(**{f: body[f] for f in ReviewZone.__dataclass_fields__})
    if _threshold_path(run_dir, alpha, delta).exists():
        tau = load_threshold(run_dir, alpha, delta).tau
        if tau != zone.tau:
            raise ValueError(f"review zone tau {zone.tau} differs from the C4 threshold {tau}")
    return zone


def load_review_config(path: str | Path = REVIEW_CONFIG) -> tuple[list[float], float]:
    """(ratios, demo_ratio) from review_zone.yaml, validated."""
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    ratios = [float(r) for r in cfg.get("ratios") or []]
    demo = float(cfg["demo_ratio"]) if "demo_ratio" in cfg else math.nan
    if not ratios:
        raise ValueError(f"{path}: ratios is empty")
    if any(not (math.isfinite(r) and r >= 1) for r in ratios):
        raise ValueError(f"{path}: every ratio must be >= 1, got {ratios}")
    if any(a >= b for a, b in zip(ratios, ratios[1:], strict=False)):
        raise ValueError(f"{path}: ratios must be sorted with no duplicates, got {ratios}")
    if demo not in ratios:
        raise ValueError(f"{path}: demo_ratio {demo:g} is not one of the ratios {ratios}")
    return ratios, demo
