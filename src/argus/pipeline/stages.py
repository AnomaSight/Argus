"""Pipeline stages (A2.6): features -> banks -> scores, each skipped when its output exists for
the same key.

Every stage has ``plan(spec) -> StagePlan`` and ``run(spec, *, force) -> dict``. ``plan`` is
cheap: it reads small files (the manifest, ``bank.json``, ``run.json``) and checks whether files
exist; it never loads features, banks or models, so a finished config re-runs in seconds.

- **features**: key = feature cache folder + manifest SHA-256; done when every manifest row
  (all roles) is cached. Run: ``cache.fill`` (the same as ``argus features``).
- **banks**: key = the four planned bank ``config_hash``es (A2.3); done when the saved banks
  carry them. Run: ``support_features`` -> ``build_banks`` -> ``save_banks`` (``argus banks``
  calls this stage).
- **scores**, per setting: key = ``stage_key`` (bank config_hash, feature key, manifest SHA-256,
  the scoring constants and ``SCORES_VERSION``); done when ``run.json`` carries it and every
  file exists. Run: score the manifest's non-support rows from the float16 cache through
  ``score_images`` (features loaded once per category and seed, each bank once), time
  ``ms_per_image`` on the detector's own path, check C3 rule 1 against ``load_detector``, and
  write the C2 folder with ``write_run``. A rule-1 failure publishes nothing.

``run.json``'s ``config_hash`` is copied from the bank's ``bank.json`` (A2.3 D2), so C3's "same
as the matching C2 run.json" holds and C4's staleness follows the bank; ``stage_key`` and
``config_digest`` (in the extra ``pipeline`` block) are the runner's own.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

import argus
from argus.data import splits
from argus.data.transforms import input_size, load_image
from argus.features.backbone import device_name, resolve_device
from argus.memory import bank as B
from argus.pipeline.c2 import c2_order, write_run
from argus.scoring.patchcore import score_images
from argus.utils import config as paths
from argus.utils.memory import sync

log = logging.getLogger(__name__)
STAGES = ("features", "banks", "scores")
SCORES_VERSION = 1  # bump when the scores stage changes what it writes
RTOL, ATOL = 1e-4, 1e-5  # C3 rule 1
_clock = time.perf_counter  # replaced in tests


@dataclass
class RunSpec:
    """One (dataset, category, seed) and everything the stages need. Paths come from here,
    never hard-coded, so A2.7's baseline is a config and a manifest away."""

    dataset: str
    category: str
    seed: int
    cfg: dict
    artifacts: Path
    scores_root: Path
    manifest: Path
    data_dir: Path
    cache: object  # a FeatureCache (injectable for tests)
    settings: tuple[str, ...] = B.SETTINGS
    dataset_config: Path | None = None
    seconds: dict = field(default_factory=dict)
    _rows: list | None = field(default=None, repr=False)
    _sha: str | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return f"{self.dataset}/{self.category}/seed{self.seed}"

    @property
    def preset(self) -> str:
        return self.cfg["preprocess"]

    def rows(self) -> list[dict]:
        if self._rows is None:
            if not self.manifest.is_file():
                raise FileNotFoundError(
                    f"no split manifest {self.manifest}; run `make splits` first"
                )
            self._rows = splits.read_manifest(self.manifest)
        return self._rows

    def manifest_sha256(self) -> str:
        if self._sha is None:
            self.rows()
            self._sha = B.manifest_sha256(self.manifest)
        return self._sha

    @property
    def feature_key(self) -> str:
        return self.cache.root.name

    def run_dir(self, setting: str) -> Path:
        return self.scores_root / self.dataset / self.category / setting / f"seed{self.seed}"

    def bank_dir(self, setting: str) -> Path:
        info = {"dataset": self.dataset, "category": self.category, "setting": setting,
                "seed": self.seed}  # fmt: skip
        return B.bank_dir(self.artifacts, info)


@dataclass(frozen=True)
class StagePlan:
    stage: str
    key: str
    done: bool
    detail: str = ""


@dataclass
class StageResult:
    stage: str
    name: str
    key: str
    status: str  # "done" (skipped), "ran", "failed" or "planned" (dry run)
    seconds: float = 0.0
    detail: dict = field(default_factory=dict)
    error: str | None = None


def _sha12(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# --- features ----------------------------------------------------------------------------------


def fill_features(cache, rows: dict[str, str]) -> dict:
    """Compute the missing features of ``rows`` (image_id -> path); shared with ``argus
    features``. Returns images, hits, computed and seconds."""
    ids = sorted(rows)
    t0 = time.perf_counter()
    computed = cache.fill(ids, [rows[i] for i in ids])
    return {"images": len(ids), "hits": len(ids) - computed, "computed": computed,
            "seconds": time.perf_counter() - t0}  # fmt: skip


class FeaturesStage:
    name = "features"

    def plan(self, spec: RunSpec) -> StagePlan:
        ids = {r["image_id"] for r in spec.rows()}
        missing = sum(not spec.cache.path(i).is_file() for i in ids)
        key = f"{spec.feature_key}+{spec.manifest_sha256()[:12]}"
        return StagePlan(self.name, key, missing == 0, f"{missing} of {len(ids)} images missing")

    def run(self, spec: RunSpec, *, force: bool = False) -> dict:
        return fill_features(spec.cache, {r["image_id"]: r["path"] for r in spec.rows()})


# --- banks -------------------------------------------------------------------------------------


class BanksStage:
    name = "banks"

    def planned(self, spec: RunSpec) -> dict[str, str]:
        configs = B.bank_configs(
            spec.dataset, spec.category, spec.seed, spec.preset,
            manifest_sha256=spec.manifest_sha256(), feature_key=spec.feature_key,
        )  # fmt: skip
        return {s: B.config_hash(c) for s, c in configs.items()}

    def plan(self, spec: RunSpec) -> StagePlan:
        want = self.planned(spec)
        saved = B.saved_hashes(spec.artifacts, spec.dataset, spec.category, spec.seed)
        stale = [s for s in B.SETTINGS if saved[s] != want[s]]
        detail = f"to build: {', '.join(stale)}" if stale else "all four saved"
        return StagePlan(self.name, _sha12(want), not stale, detail)

    def run(self, spec: RunSpec, *, force: bool = False) -> dict:
        t0 = time.perf_counter()
        sup = B.support_features(
            spec.dataset, spec.category, spec.seed, cache=spec.cache,
            artifacts_dir=spec.artifacts, config_path=spec.dataset_config,
        )  # fmt: skip
        t_feat = time.perf_counter() - t0
        banks, coreset = B.build_banks(
            sup.features,
            dataset=spec.dataset,
            category=spec.category,
            seed=spec.seed,
            preprocess=sup.preset,
            manifest_sha256=sup.manifest_sha256,
            feature_key=sup.feature_key,
            support_ids=sup.image_ids,
            device=spec.cfg["banks"]["device"],
        )
        t_build = time.perf_counter() - t0 - t_feat
        saved = B.save_banks(banks, coreset, spec.artifacts, force=force)
        return {"images": len(sup.image_ids), "n": len(sup.features), "features_s": t_feat,
                "build_s": t_build, "banks": banks, "folders": saved}  # fmt: skip


def _folder_mib(folder: Path) -> float:
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 2**20


def banks_lines(spec: RunSpec, detail: dict) -> list[str]:
    """``argus banks``' report for one built combination."""
    banks = detail["banks"]
    g = banks["m10"].meta["greedy"]
    lines = [
        f"{spec.name}: {detail['images']} images, N = {detail['n']:,}, features "
        f"{detail['features_s']:.1f} s, build {detail['build_s']:.1f} s (greedy on "
        f"{g['device']}, {g['method']})"
    ]
    for s, b in banks.items():
        i = b.info
        lines.append(
            f"  {s:5s} size {i['coreset_size']:>7,}  fraction {b.coreset_fraction:.4f}  "
            f"setup_s {b.setup_s:7.2f}  bank_mb {i['bank_mb']:8.2f}  "
            f"hash {i['config_hash']}  disk {_folder_mib(detail['folders'][s]):7.1f} MiB"
        )
    lines.append(f"  aso_search_s {banks['aso'].meta['aso_search_s']:.2f}")
    return lines


# --- scores ------------------------------------------------------------------------------------


def git_commit() -> str:
    """Full HEAD hash, plus "-dirty" for uncommitted changes to tracked files; "unknown" if git
    or the repository is missing. Never raises."""
    try:
        run = dict(cwd=paths.REPO_ROOT, capture_output=True, text=True, timeout=10, check=True)
        head = subprocess.run(["git", "rev-parse", "HEAD"], **run).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], **run
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("git_commit: %s; recording 'unknown'", e)
        return "unknown"
    return head + ("-dirty" if status.strip() else "")


def _scoring_constants(cfg: dict) -> dict:
    s = cfg["scoring"]
    return {"k": s["k"], "sigma": s["sigma"], "feature_storage": s["feature_storage"],
            "reweight_b": s["reweight_b"]}  # fmt: skip


class ScoresStage:
    name = "scores"

    def stage_key(self, spec: RunSpec, bank_hash: str) -> str:
        return _sha12({
            "bank_config_hash": bank_hash, "feature_key": spec.feature_key,
            "manifest_sha256": spec.manifest_sha256(), "scoring": _scoring_constants(spec.cfg),
            "scores_version": SCORES_VERSION,
        })  # fmt: skip

    def _scored_rows(self, spec: RunSpec) -> list[dict]:
        return c2_order([r for r in spec.rows() if r["role"] != "support"])

    def _done(self, spec: RunSpec, setting: str, key: str) -> bool:
        run_dir = spec.run_dir(setting)
        try:
            info = json.loads((run_dir / "run.json").read_text())
        except (OSError, ValueError):
            return False
        if (info.get("pipeline") or {}).get("stage_key") != key:
            return False
        if not (run_dir / "scores.parquet").is_file():
            return False
        rows = self._scored_rows(spec)
        return all((run_dir / f"heatmaps/{r['image_id']}.npy").is_file() for r in rows)

    def keys(self, spec: RunSpec) -> dict[str, str]:
        planned = BanksStage().planned(spec)
        return {s: self.stage_key(spec, planned[s]) for s in spec.settings}

    def todo(self, spec: RunSpec) -> list[str]:
        return [s for s, k in self.keys(spec).items() if not self._done(spec, s, k)]

    def plan(self, spec: RunSpec) -> StagePlan:
        keys = self.keys(spec)
        todo = [s for s, k in keys.items() if not self._done(spec, s, k)]
        detail = f"to score: {', '.join(todo)}" if todo else f"all {len(keys)} settings scored"
        return StagePlan(self.name, _sha12(keys), not todo, detail)

    def run(self, spec: RunSpec, *, force: bool = False) -> dict:
        keys = self.keys(spec)
        settings = list(spec.settings) if force else self.todo(spec)
        planned = BanksStage().planned(spec)
        dev = resolve_device(spec.cfg["device"])
        rb = spec.cfg["scoring"]["reweight_b"]
        rows = self._scored_rows(spec)
        size = input_size(spec.preset)

        # Banks: each loaded once, checked against the planned hash, held as float32.
        banks, infos = {}, {}
        for s in settings:
            bank = B.load_bank(spec.bank_dir(s))
            if bank.info["config_hash"] != planned[s]:
                raise RuntimeError(
                    f"{spec.bank_dir(s)} has config_hash {bank.info['config_hash']}, expected "
                    f"{planned[s]}: run the banks stage first"
                )
            banks[s] = torch.from_numpy(bank.features).to(dev, torch.float32)
            infos[s] = bank

        # Score every row from the float16 cache, once per batch for all banks.
        t0 = time.perf_counter()
        out = {s: ([], []) for s in settings}
        bs = spec.cfg["scoring"]["batch_size"]
        for start in range(0, len(rows), bs):
            chunk = rows[start : start + bs]
            feats = spec.cache.get_features([r["image_id"] for r in chunk],
                                            [r["path"] for r in chunk])  # fmt: skip
            side = math.isqrt(feats.shape[1])
            f = torch.from_numpy(feats).to(dev)
            for s in settings:
                sc, maps = score_images(f, (side, side), banks[s], size, reweight_b=rb)
                out[s][0].append(sc)
                out[s][1].append(maps.astype(np.float16))
        scores_s = time.perf_counter() - t0
        del banks

        detail = {}
        for s in settings:
            scores = np.concatenate(out[s][0]) if rows else np.zeros(0, np.float32)
            maps = np.concatenate(out[s][1]) if rows else np.zeros((0, *size), np.float16)
            if not np.isfinite(maps).all():
                raise ValueError(f"{spec.name} {s}: heatmaps overflow float16")
            timing = self._time_and_check(spec, s, rows, scores, dev, rb)
            run_info = self._run_info(spec, s, infos[s], dev, keys[s], timing, scores_s)
            write_run(spec.run_dir(s), rows, scores, maps, run_info, force=force,
                      artifacts_dir=spec.artifacts)  # fmt: skip
            detail[s] = {"rows": len(rows), "ms_per_image": run_info["ms_per_image"],
                         "rule1_max_rel": timing["rule1_max_rel"],
                         "disk_mib": _folder_mib(spec.run_dir(s))}  # fmt: skip
        return {"settings": detail, "scores_s": scores_s}

    def _time_and_check(self, spec, setting, rows, scores, dev, rb) -> dict:
        """ms_per_image on the detector's own tensor path (batch 1, synchronised, warm-up
        excluded, preprocessing outside the timed region) and the C3 rule 1 guard."""
        warmup, images = spec.cfg["timing"]["warmup"], spec.cfg["timing"]["images"]
        n = min(warmup + images, len(rows))
        if n < warmup + images:
            log.warning("%s: only %d rows for timing (%d + %d wanted)", spec.name, n, warmup,
                        images)  # fmt: skip
        warmup = min(warmup, n - 1)
        det = argus.load_detector(spec.bank_dir(setting), device=str(dev))
        xs = [det._transform(load_image(spec.data_dir, r["path"]))[None] for r in rows[:n]]
        times, det_scores = [], []
        t_all = time.perf_counter()
        for x in xs:
            x = x.to(dev)
            sync(dev)
            t0 = _clock()
            sc, _ = det._score_tensor(x, reweight_b=rb)
            sync(dev)
            times.append(_clock() - t0)
            det_scores.append(float(sc[0]))
        det_scores = np.asarray(det_scores, np.float64)
        ref = np.asarray(scores[:n], np.float64)
        diff = np.abs(det_scores - ref)
        rel = float((diff / np.maximum(np.abs(ref), 1e-12)).max()) if n else 0.0
        if n and not np.allclose(det_scores, ref, rtol=RTOL, atol=ATOL):
            raise RuntimeError(
                f"{spec.name} {setting}: C3 rule 1 fails, load_detector differs from the "
                f"pipeline by up to {diff.max():.2e} (relative {rel:.2e}); nothing published"
            )
        timed = times[warmup:]
        return {"ms_per_image": 1000 * float(np.mean(timed)) if timed else 0.0,
                "rule1_max_abs": float(diff.max()) if n else 0.0, "rule1_max_rel": rel,
                "timed_images": len(timed), "seconds": time.perf_counter() - t_all}  # fmt: skip

    def _run_info(self, spec, setting, bank, dev, key, timing, scores_s) -> dict:
        info = bank.info
        try:
            manifest_rel = spec.manifest.resolve().relative_to(spec.artifacts.resolve())
        except ValueError:
            raise ValueError(f"{spec.manifest} is not under {spec.artifacts}") from None
        return {
            "schema_version": 1,
            "config_hash": info["config_hash"],  # copied from bank.json (A2.3 D2)
            "dataset": spec.dataset,
            "category": spec.category,
            "setting": setting,
            "seed": spec.seed,
            "split_manifest": manifest_rel.as_posix(),
            "preprocess": info["preprocess"],
            "input_size": list(info["input_size"]),
            "coreset_size": info["coreset_size"],
            "coreset_fraction": bank.meta["coreset_fraction"],
            "bank_mb": info["bank_mb"],
            "setup_s": bank.meta["setup_s"],
            "ms_per_image": round(timing["ms_per_image"], 3),
            "device": device_name(dev),
            "git_commit": git_commit(),
            "pipeline": {
                "stage_key": key,
                "config_digest": paths.config_digest(spec.cfg),
                "feature_key": spec.feature_key,
                "manifest_sha256": spec.manifest_sha256(),
                "scoring": _scoring_constants(spec.cfg),
                "rule1_max_abs": timing["rule1_max_abs"],
                "rule1_max_rel": timing["rule1_max_rel"],
                "seconds": {
                    "features": spec.seconds.get("features", 0.0),
                    "banks": spec.seconds.get("banks", 0.0),
                    "scores": scores_s,
                    "timing": timing["seconds"],
                },
                "argus_version": argus.__version__,
            },
        }


STAGE_OBJECTS = {"features": FeaturesStage(), "banks": BanksStage(), "scores": ScoresStage()}
