"""``argus run``: features -> banks -> scores for each (category, seed), skipping done stages
(A2.6). See ``pipeline.stages`` for what each stage keys on."""

from __future__ import annotations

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
    if cfg.get("split", "c1") == "c1":
        return splits.manifest_path(artifacts, dataset, category, seed)
    raise ValueError(f"unknown split {cfg.get('split')!r}")  # A2.7 adds its baseline here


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
    scores_root = Path(scores_dir) if scores_dir else artifacts / cfg["outputs"]["scores"]
    cache = cache if cache is not None else make_cache(cfg, data_dir)
    echo(f"argus run {Path(experiment).name}: {dataset} {cats} seeds {seeds} settings "
         f"{cfg['settings']} stages {list(stages)} config {paths.config_digest(cfg)}"
         f"{' (dry run)' if dry_run else ''}{' (force)' if force else ''}")  # fmt: skip
    results: list[StageResult] = []
    for cat in cats:
        for seed in seeds:
            spec = RunSpec(
                dataset=dataset, category=cat, seed=seed, cfg=cfg, artifacts=artifacts,
                scores_root=scores_root, data_dir=data_dir, cache=cache,
                manifest=manifest_for(cfg, artifacts, dataset, cat, seed),
                settings=tuple(cfg["settings"]), dataset_config=dataset_config,
            )  # fmt: skip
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
