"""Writing C2 run folders (A2.6), shared with the stress runs (P3.4).

``write_run`` builds the whole folder (heatmaps, ``scores.parquet``, then ``run.json`` last) in
a temporary tree, runs P2.3's ``check_run`` on it, and only then swaps it into place, carrying
an existing ``thresholds/`` over so that C4 decides whether each one is stale. On any failure
the old folder is left intact and nothing temporary remains.

The temporary tree mirrors the real layout (``{root}/.tmp-<random>/{dataset}/{category}/
{setting}/seed{n}``, ``root`` being the folder above ``{dataset}``), because ``check_run``
checks the folder names against ``run.json``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import secrets
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from argus.evaluation.fake_scores import SCORES_SCHEMA
from argus.evaluation.schema_check import SchemaError, check_run
from argus.utils import config as paths

log = logging.getLogger(__name__)
ROLE_ORDER = ("calib", "eval_normal", "test")
ROW_KEYS = ("image_id", "role", "label", "defect_type", "mask_path")


def c2_order(rows: list[dict]) -> list[dict]:
    """Rows sorted as C2 wants them: role (calib, eval_normal, test), then image_id."""
    return sorted(rows, key=lambda r: (ROLE_ORDER.index(r["role"]), r["image_id"]))


def _stage_key(info: dict) -> str | None:
    return (info.get("pipeline") or {}).get("stage_key")


@contextlib.contextmanager
def _artifacts_env(artifacts_dir: Path):
    """check_run resolves split_manifest against $ARGUS_ARTIFACTS_DIR."""
    old = os.environ.get("ARGUS_ARTIFACTS_DIR")
    os.environ["ARGUS_ARTIFACTS_DIR"] = str(artifacts_dir)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("ARGUS_ARTIFACTS_DIR", None)
        else:
            os.environ["ARGUS_ARTIFACTS_DIR"] = old


def _write_contents(run_dir: Path, rows, scores, heatmaps, run_info) -> None:
    cols: dict[str, list] = {name: [] for name in SCORES_SCHEMA.names}
    for row, score, hm in zip(rows, scores, heatmaps, strict=True):
        rel = f"heatmaps/{row['image_id']}.npy"
        (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        np.save(run_dir / rel, np.asarray(hm, dtype=np.float16))
        values = (row["image_id"], row["role"], int(row["label"]), row["defect_type"],
                  float(score), rel, row["mask_path"])  # fmt: skip
        for name, value in zip(SCORES_SCHEMA.names, values, strict=True):
            cols[name].append(value)
    pq.write_table(pa.table(cols, schema=SCORES_SCHEMA), run_dir / "scores.parquet")
    (run_dir / "run.json").write_text(_run_json_text(run_info), encoding="utf-8")  # last


def _run_json_text(run_info: dict) -> str:
    return json.dumps(run_info, indent=2, sort_keys=True) + "\n"


def _stale_thresholds(run_dir: Path) -> list[str]:
    folder = run_dir / "thresholds"
    if not folder.is_dir():
        return []
    config_hash = json.loads((run_dir / "run.json").read_text())["config_hash"]
    digest = hashlib.sha256((run_dir / "scores.parquet").read_bytes()).hexdigest()
    stale = []
    for f in sorted(folder.glob("*.json")):
        body = json.loads(f.read_text())
        if body.get("config_hash") != config_hash or body.get("scores_sha256") != digest:
            stale.append(f.name)
    return stale


def write_run(
    run_dir: str | Path,
    rows: list[dict],
    scores,
    heatmaps,
    run_info: dict,
    *,
    force: bool = False,
    artifacts_dir: str | Path | None = None,
) -> Path:
    """Write one C2 run folder atomically and return it.

    ``rows``: dicts with image_id, role, label, defect_type, mask_path, in C2 order;
    ``scores`` (N,) and ``heatmaps`` (N, H, W) align with them (heatmaps stored as float16).
    ``run_info``: every C2 run.json key (plus any extras, such as A2.6's ``pipeline``).
    ``artifacts_dir``: where ``split_manifest`` resolves (default: ``$ARGUS_ARTIFACTS_DIR``).

    An existing folder is replaced only if its ``pipeline.stage_key`` equals the new one (a
    rebuild of the same thing) or ``force`` is set; otherwise FileExistsError, because its
    thresholds would go stale. Raises SchemaError if the new folder fails ``check_run``.
    """
    run_dir = Path(run_dir)
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else paths.artifacts_dir()
    heatmaps = np.asarray(heatmaps)
    if len(rows) != len(scores) or len(rows) != len(heatmaps):
        raise ValueError(f"{len(rows)} rows, {len(scores)} scores, {len(heatmaps)} heatmaps")
    if heatmaps.size and not np.isfinite(heatmaps.astype(np.float16)).all():
        raise ValueError("heatmaps are not finite in float16")
    if run_dir.exists() and not force:
        try:
            old = json.loads((run_dir / "run.json").read_text())
        except (OSError, ValueError):
            old = {}
        new_key, old_key = _stage_key(run_info), _stage_key(old)
        if new_key is None or new_key != old_key:
            raise FileExistsError(
                f"{run_dir} holds a run with stage key {old_key}, not {new_key}; its thresholds "
                "would go stale. Pass force (argus run --force) to replace it"
            )

    root = run_dir.parents[3]  # the folder above {dataset}
    token = secrets.token_hex(4)
    tmp_root = root / f".tmp-{token}"
    tmp = tmp_root / Path(*run_dir.parts[-4:])
    old_dir = run_dir.parent / f".{run_dir.name}.old-{token}"
    moved_thresholds = moved_old = False
    try:
        tmp.mkdir(parents=True)
        _write_contents(tmp, rows, scores, heatmaps, run_info)
        with _artifacts_env(artifacts_dir):
            problems = check_run(tmp)
        if problems:
            raise SchemaError(run_dir, problems)
        if (run_dir / "thresholds").is_dir():
            os.replace(run_dir / "thresholds", tmp / "thresholds")
            moved_thresholds = True
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        if run_dir.exists():
            os.replace(run_dir, old_dir)
            moved_old = True
        os.replace(tmp, run_dir)
    except BaseException:
        if moved_old and not run_dir.exists():
            os.replace(old_dir, run_dir)
        if moved_thresholds and not (run_dir / "thresholds").exists():
            os.replace(tmp / "thresholds", run_dir / "thresholds")
        raise
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    shutil.rmtree(old_dir, ignore_errors=True)
    if moved_thresholds:
        stale = _stale_thresholds(run_dir)
        log.info("%s: carried thresholds over; stale now: %s", run_dir, stale or "none")
    return run_dir
