"""The memory banks the API serves (P3.2): real C3 detectors, found on disk, loaded lazily.

A bank under ``artifacts/banks/{dataset}/{category}/{setting}/seed{n}/`` is listed when its
matching C2 run ``artifacts/scores/<same id>/`` has a valid threshold file for the backend's
target (C5: "listed only if its threshold file exists"). Listing reads only small files;
the bank itself is loaded on the first ``/inspect`` and then kept (C3 has no lock, so each
model carries its own, rule 3).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from app import config
from app.schemas import ModelInfo, ReviewBand
from argus.calibration.review_zone import load_review_config, load_review_zone
from argus.calibration.tolerance import load_threshold
from argus.evaluation.report import load_targets

ALPHA = float(os.environ.get("ARGUS_ALPHA", "0.05"))
DELTA = load_targets()[1]
RATIO = load_review_config()[1]  # the review band the demo serves (A4.1's demo_ratio)
DEVICE = os.environ.get("ARGUS_DEVICE", "auto")


@dataclass
class Model:
    meta: ModelInfo
    bank_dir: Path
    heatmap_range: tuple[float, float]
    lock: threading.Lock = field(default_factory=threading.Lock)
    _detector: object | None = None

    def detector(self):
        """Load once, on first use. Call with ``lock`` held."""
        if self._detector is None:
            from argus import load_detector  # torch import only when a model is used

            self._detector = load_detector(self.bank_dir, device=DEVICE)
        return self._detector


def heatmap_range(run_dir: Path, tau: float) -> tuple[float, float]:
    """Fixed colour range per model (C5), from calib rows only: the lowest calib image score
    maps to transparent, tau sits mid-scale, so a good image looks calm."""
    calib = pq.read_table(
        run_dir / "scores.parquet", columns=["score"], filters=[("role", "==", "calib")]
    )
    lo = float(min(calib.column("score").to_numpy().min(), tau))
    hi = tau + max(tau - lo, 1e-3)
    return round(lo, 4), round(hi, 4)


def discover(artifacts: Path, alpha: float = ALPHA, delta: float = DELTA) -> dict[str, Model]:
    models = {}
    for bank_json in sorted((artifacts / "banks").glob("*/*/*/seed*/bank.json")):
        bank_dir = bank_json.parent
        model_id = bank_dir.relative_to(artifacts / "banks").as_posix()
        run_dir = artifacts / "scores" / model_id
        info = json.loads(bank_json.read_text())
        try:
            th = load_threshold(run_dir, alpha, delta)
            run = json.loads((run_dir / "run.json").read_text())
        except (FileNotFoundError, ValueError):
            continue  # no tau (or a stale one) for this target: not servable
        if run["config_hash"] != info["config_hash"]:
            continue  # scores came from a different bank: their tau does not apply
        try:  # P4.4: the review band, when A4.1's file for this target exists and is current
            band = ReviewBand(**load_review_zone(run_dir, alpha, RATIO, delta).as_band())
        except (FileNotFoundError, ValueError):
            band = None
        meta = ModelInfo(
            model_id=model_id,
            dataset=info["dataset"],
            category=info["category"],
            setting=info["setting"],
            seed=info["seed"],
            coreset_size=info["coreset_size"],
            bank_mb=info["bank_mb"],
            tau=th.tau,
            alpha=th.alpha,
            delta=th.delta,
            review_band=band,
        )
        models[model_id] = Model(meta, bank_dir, heatmap_range(run_dir, th.tau))
    return models


class ModelRegistry:
    def __init__(self):
        self._models: dict[str, Model] | None = None
        self._lock = threading.Lock()

    def _all(self) -> dict[str, Model]:
        with self._lock:
            if self._models is None:
                self._models = discover(config.ARTIFACTS_DIR)
            return self._models

    def reload(self) -> None:
        with self._lock:
            self._models = None

    def list(self) -> list[ModelInfo]:
        models = self._all()
        return [models[k].meta for k in sorted(models)]

    def get(self, model_id: str) -> Model:
        """Raises KeyError for an unknown id. Ids are only ever dict keys, never paths."""
        return self._all()[model_id]


registry = ModelRegistry()
