"""Stress scoring (task P3.4): score perturbed eval images with the existing banks.

For one clean C2 run (scores/{dataset}/{category}/{setting}/seed{n}): load its bank through
C3's ``load_detector``, open its ``eval_normal`` and ``test`` images once, and for every
perturbation and severity write a C2 stress folder through A2.6's ``write_run``:

    scores_stress/{perturbation}/{severity}/{dataset}/{category}/{setting}/seed{n}/

No calib rows and no thresholds: the analysis (P4.1) always uses the clean run's tau. A folder
whose ``pipeline.stage_key`` already matches is skipped, so an interrupted sweep resumes.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from argus.detector import load_detector
from argus.pipeline.c2 import ROW_KEYS, write_run
from argus.pipeline.stages import git_commit
from argus.stress.perturbations import PERTURBATIONS, load_levels, perturb

STRESS_VERSION = 1
COPIED = (  # from the clean run: same bank, same split (C2 stress rules)
    "schema_version config_hash dataset category setting seed split_manifest preprocess "
    "input_size coreset_size coreset_fraction bank_mb setup_s"
).split()


def stress_dir(clean_run: Path, perturbation: str, severity: int) -> Path:
    """scores/rest -> scores_stress/{p}/{s}/rest (the inverse of analysis.clean_run_of)."""
    parts = Path(clean_run).parts
    i = parts.index("scores")
    return Path(*parts[:i], "scores_stress", perturbation, str(severity), *parts[i + 1 :])


def _stage_key(clean: dict, perturbation: str, severity: int, level: float) -> str:
    body = {
        "config_hash": clean["config_hash"],
        "clean_stage_key": (clean.get("pipeline") or {}).get("stage_key"),
        "perturbation": perturbation,
        "severity": severity,
        "level": level,
        "version": STRESS_VERSION,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]


def _done(run_dir: Path, key: str) -> bool:
    try:
        info = json.loads((run_dir / "run.json").read_text())
    except (OSError, ValueError):
        return False
    return (info.get("pipeline") or {}).get("stage_key") == key


def _eval_rows(clean_run: Path, artifacts: Path) -> tuple[list[dict], list[str]]:
    """eval_normal + test rows in C2 order, and each image's C1 path from the manifest."""
    info = json.loads((clean_run / "run.json").read_text())
    rows = pq.read_table(
        clean_run / "scores.parquet",
        columns=list(ROW_KEYS),
        filters=[("role", "in", ["eval_normal", "test"])],
    ).to_pylist()
    paths = pd.read_csv(artifacts / info["split_manifest"], dtype=str).set_index("image_id").path
    return rows, [paths[r["image_id"]] for r in rows]


def stress_one(
    clean_run: Path,
    *,
    artifacts: Path,
    data_dir: Path,
    perturbations: Iterable[str] = PERTURBATIONS,
    device: str = "auto",
    batch_size: int = 16,
    force: bool = False,
    log=print,
) -> list[Path]:
    """Every (perturbation, severity) folder for one clean run; returns the folders written."""
    from argus.data.transforms import load_image

    clean = json.loads((clean_run / "run.json").read_text())
    model_id = clean_run.relative_to(artifacts / "scores")
    levels = load_levels()
    todo = []
    for p in perturbations:
        for s, lvl in enumerate(levels[p], start=1):
            out, key = stress_dir(clean_run, p, s), _stage_key(clean, p, s, lvl)
            if force or not _done(out, key):
                todo.append((p, s, lvl, out, key))
    if not todo:
        log(f"{model_id}: every stress folder is done")
        return []

    det = load_detector(artifacts / "banks" / model_id, device=device)
    if det.info["config_hash"] != clean["config_hash"]:
        raise ValueError(f"{model_id}: bank config_hash differs from the clean run's")
    rows, paths = _eval_rows(clean_run, artifacts)
    images = [load_image(data_dir, p) for p in paths]
    commit = git_commit()
    written = []
    for p, s, lvl, out, key in todo:
        start = time.perf_counter()
        scores, heatmaps = det.score_batch([perturb(im, p, s, levels) for im in images], batch_size)
        seconds = time.perf_counter() - start
        info = {k: clean[k] for k in COPIED} | {
            "perturbation": p,
            "severity": s,
            "ms_per_image": round(seconds * 1000 / len(images), 3),
            "device": det.info["device"],
            "git_commit": commit,
            "pipeline": {"stage_key": key, "level": lvl, "seconds": round(seconds, 2)},
        }
        written.append(write_run(out, rows, scores, heatmaps, info, force=True,
                                 artifacts_dir=artifacts))  # fmt: skip
        log(f"{model_id} {p} {s} ({lvl}): {len(rows)} rows, {seconds:.1f} s")
    return written
