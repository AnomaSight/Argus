"""``argus run``: features -> banks -> scores for each (category, seed), skipping done stages
(A2.6). See ``pipeline.stages`` for what each stage keys on."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from argus.data import splits
from argus.pipeline.stages import STAGE_OBJECTS, STAGES, RunSpec, StageResult
from argus.utils import config as paths

log = logging.getLogger(__name__)


def check_seeds(cfg: dict, seeds: Sequence[int]) -> list[int]:
    """Seeds are the config's real values (20260801, ...), as in every other argus command."""
    bad = [s for s in seeds if s not in cfg["seeds"]]
    if bad:
        raise ValueError(
            f"seed(s) {bad} are not {cfg['dataset']}'s seeds {cfg['seeds']}. Seeds are the real "
            f"values: the issue's '--seeds 1 2 3' and A2.8's 'seed1' mean "
            f"{' '.join(map(str, cfg['seeds']))}"
        )
    return list(seeds)


def manifest_for(cfg: dict, artifacts: Path, dataset: str, category: str, seed: int) -> Path:
    """Where the run's split manifest lives, under ``artifacts`` (the run's root)."""
    if cfg.get("split", "c1") in paths.SPLITS:
        return splits.manifest_path(artifacts, dataset, category, seed)
    raise ValueError(f"unknown split {cfg.get('split')!r}")


def prepare_manifest(
    cfg: dict,
    artifacts: Path,
    dataset: str,
    category: str,
    seed: int,
    *,
    data_dir: Path,
    dataset_config: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[Path, list[dict] | None, str]:
    """The manifest path, plus (rows, status) for a split the runner writes itself.

    C1 manifests come from ``argus splits``: returns (path, None, ""). For ``full_train``
    (A2.7), the manifest is built from the listed images and written per seed path (the same
    bytes for every seed) if missing or different; a different existing file is refused
    without ``force``, as ``argus splits`` does. ``dry_run`` writes nothing and returns the rows
    so the plan can still be made. Raises FileExistsError on refusal, SplitError or ValueError
    for bad data.
    """
    path = manifest_for(cfg, artifacts, dataset, category, seed)
    if cfg.get("split", "c1") != "full_train":
        return path, None, ""
    rows = splits.make_full_train(dataset, category, data_dir=data_dir,
                                  config_path=dataset_config)  # fmt: skip
    problems = splits.check_full_train_manifest(
        rows, dataset=dataset, category=category, data_dir=data_dir, config_path=dataset_config
    )
    if problems:
        raise splits.SplitError(f"{path}: " + "; ".join(problems))
    content = splits.manifest_bytes(rows)
    if path.is_file() and path.read_bytes() == content:
        return path, rows, "unchanged"
    if path.is_file() and not force:
        raise FileExistsError(
            f"{path} exists with different content; re-splitting invalidates the banks and "
            "scores built on it. Pass --force only if you mean it"
        )
    status = "overwritten (--force)" if path.is_file() else "written"
    if dry_run:
        return path, rows, f"would be {status}"
    splits.write_manifest(rows, path)
    return path, rows, status


def make_cache(cfg: dict, data_dir: Path, features_dir: Path | None = None):
    from argus.features.cache import FeatureCache

    return FeatureCache(
        cfg["preprocess"],
        data_dir=data_dir,
        features_dir=features_dir,
        device=cfg["device"],
        batch_size=cfg["features"]["batch_size"],
        workers=cfg["features"]["workers"],
    )


def run(
    experiment: str | Path,
    dataset: str,
    categories: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    *,
    stages: Sequence[str] = STAGES,
    settings: Sequence[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    overrides: dict | None = None,
    artifacts: Path | None = None,
    data_dir: Path | None = None,
    scores_dir: Path | None = None,
    cache=None,
    dataset_config: Path | None = None,
    echo: Callable[[str], None] = print,
) -> list[StageResult]:
    """Plan every stage per (category, seed), print the plan, and run what is not done (all
    of ``stages`` with ``force``). ``dry_run`` prints the plan and writes nothing. A failing
    stage stops its (category, seed); the rest go on."""
    overrides = dict(overrides or {})
    if settings:
        overrides["settings"] = list(settings)
    cfg = paths.load_run_config(experiment, dataset, overrides, dataset_config=dataset_config)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; stages are {STAGES}")
    cats = list(categories or cfg["categories"])
    if bad := [c for c in cats if c not in cfg["categories"]]:
        raise ValueError(f"not a category in the {dataset} config: {', '.join(bad)}")
    seeds = check_seeds(cfg, seeds or cfg["seeds"])
    artifacts = Path(artifacts) if artifacts else paths.artifacts_dir()
    data_dir = Path(data_dir) if data_dir else paths.data_dir()
    # The run's root (A2.7's baseline: artifacts/baseline) holds its splits, banks and scores.
    # The feature cache is not under it: make_cache follows features_dir(), so it is shared.
    root = artifacts / cfg["outputs"].get("root", "")
    scores_root = Path(scores_dir) if scores_dir else root / cfg["outputs"]["scores"]
    cache = cache if cache is not None else make_cache(cfg, data_dir)
    echo(f"argus run {Path(experiment).name}: {dataset} {cats} seeds {seeds} settings "
         f"{cfg['settings']} stages {list(stages)} config {paths.config_digest(cfg)}"
         f"{' (dry run)' if dry_run else ''}{' (force)' if force else ''}")  # fmt: skip
    results: list[StageResult] = []
    for cat in cats:
        for seed in seeds:
            name = f"{dataset}/{cat}/seed{seed}"
            try:
                manifest, rows, status = prepare_manifest(
                    cfg, root, dataset, cat, seed, data_dir=data_dir,
                    dataset_config=dataset_config, force=force, dry_run=dry_run,
                )  # fmt: skip
            except (OSError, ValueError) as e:
                results.append(StageResult("manifest", name, "?", "failed", error=str(e)))
                echo(f"{name} {'manifest':8s} FAIL  {e}")
                continue
            if status:
                echo(f"{name} {'manifest':8s} {status}  {manifest}")
            spec = RunSpec(
                dataset=dataset, category=cat, seed=seed, cfg=cfg, artifacts=root,
                scores_root=scores_root, data_dir=data_dir, cache=cache, manifest=manifest,
                settings=tuple(cfg["settings"]), dataset_config=dataset_config,
            )  # fmt: skip
            if rows is not None and not manifest.is_file():  # a dry run's unwritten manifest
                spec._rows = rows
                spec._sha = hashlib.sha256(splits.manifest_bytes(rows)).hexdigest()
            for name in [s for s in STAGES if s in stages]:
                stage = STAGE_OBJECTS[name]
                t0 = time.perf_counter()
                try:
                    plan = stage.plan(spec)
                except Exception as e:  # noqa: BLE001 - reported, then the next (cat, seed)
                    results.append(StageResult(name, spec.name, "?", "failed", error=str(e)))
                    echo(f"{spec.name} {name:8s} FAIL  {e}")
                    break
                todo = force or not plan.done
                if dry_run or not todo:
                    status = "planned" if dry_run else "done"
                    results.append(StageResult(name, spec.name, plan.key, status,
                                               time.perf_counter() - t0))  # fmt: skip
                    word = ("run" if todo else "done") if dry_run else "done"
                    echo(f"{spec.name} {name:8s} {word:4s}  key {plan.key}  {plan.detail}")
                    continue
                try:
                    detail = stage.run(spec, force=force)
                except Exception as e:  # noqa: BLE001
                    sec = time.perf_counter() - t0
                    results.append(StageResult(name, spec.name, plan.key, "failed", sec,
                                               error=f"{type(e).__name__}: {e}"))  # fmt: skip
                    echo(f"{spec.name} {name:8s} FAIL  key {plan.key}  {sec:.1f} s  "
                         f"{type(e).__name__}: {e}")  # fmt: skip
                    log.debug("stage failed", exc_info=True)
                    break
                sec = time.perf_counter() - t0
                spec.seconds[name] = sec
                results.append(StageResult(name, spec.name, plan.key, "ran", sec, detail))
                echo(f"{spec.name} {name:8s} ran   key {plan.key}  {sec:.1f} s  "
                     f"{_summary(name, detail)}")  # fmt: skip
    return results


def _summary(stage: str, d: dict) -> str:
    if stage == "features":
        return f"{d['images']} images: {d['hits']} cached, {d['computed']} computed"
    if stage == "banks":
        sizes = ", ".join(f"{s} {b.info['coreset_size']:,}" for s, b in d["banks"].items())
        return f"{d['images']} images, N = {d['n']:,}: {sizes}"
    return "; ".join(
        f"{s}: {v['rows']} rows, {v['ms_per_image']:.1f} ms/image, rule 1 rel "
        f"{v['rule1_max_rel']:.1e}, {v['disk_mib']:.1f} MiB"
        for s, v in d["settings"].items()
    )
