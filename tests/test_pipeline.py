"""Pipeline runner (A2.6) end to end on a tiny fake dataset (random-weight backbone, CPU)."""

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from argus import cli
from argus import detector as D
from argus.calibration.tolerance import fit_threshold, load_threshold, save_threshold
from argus.data import splits
from argus.data.transforms import image_transform
from argus.evaluation.report import build_report
from argus.evaluation.schema_check import check_run
from argus.features.cache import FeatureCache
from argus.features.patch_features import patch_features
from argus.memory import bank as B
from argus.pipeline import c2, runner, stages
from argus.utils import config as C
from tests.conftest import write_config

EXP = C.REPO_ROOT / "configs" / "experiments" / "memory_sweep.yaml"
S1, S2 = 20260801, 20260802
SETTINGS = ("m100", "m10", "m1", "aso")
OVERRIDES = {"device": "cpu", "banks": {"device": "cpu"}, "timing": {"warmup": 2, "images": 3},
             "scoring": {"batch_size": 8}}  # fmt: skip


def _png(path: Path, seed: int, defect=False, mode="RGB"):
    rng = np.random.default_rng(seed)
    a = np.kron(rng.normal(128, 14, (8, 8, 3)), np.ones((8, 8, 1)))
    if defect:
        a[20:40, 24:44] = (240, 30, 30)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert(mode).save(path)


def _mask(path: Path):
    m = np.zeros((64, 64), np.uint8)
    m[20:40, 24:44] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m).save(path)


def _dataset(root: Path, cat: str, train: int, start: int):
    base = root / "mvtec_ad" / cat
    for i in range(train):
        _png(base / f"train/good/{i:03d}.png", start + i)
    for i in range(3):
        _png(base / f"test/good/{i:03d}.png", start + 100 + i)
    for dtype, n in (("crack", 3), ("hole", 2)):
        for i in range(n):
            _png(base / f"test/{dtype}/{i:03d}.png", start + 200 + 10 * len(dtype) + i, True)
            _mask(base / f"ground_truth/{dtype}/{i:03d}_mask.png")


class Extractor:
    """The detector's own random-weight backbone, so C3 rule 1 can hold exactly."""

    def __init__(self):
        self.net = D._backbone(None, "cpu")
        self.t = image_transform("patchcore")
        self.images = 0

    def __call__(self, images):
        self.images += len(images)
        return patch_features(self.net, torch.stack([self.t(im) for im in images]))[0].numpy()


@dataclass
class Env:
    root: Path
    data: Path
    art: Path
    cfg: Path
    cache: FeatureCache
    ex: Extractor

    def run(self, **kw):
        kw.setdefault("categories", ["nut"])
        kw.setdefault("seeds", [S1])
        over = {**OVERRIDES, **kw.pop("overrides", {})}
        return runner.run(EXP, "mvtec_ad", overrides=over, artifacts=kw.pop("art", self.art),
                          data_dir=self.data, cache=self.cache, dataset_config=self.cfg,
                          echo=kw.pop("echo", lambda m: None), **kw)  # fmt: skip

    def copy(self, tmp_path) -> "Env":
        art = tmp_path / "art"
        shutil.copytree(self.art, art)
        return Env(self.root, self.data, art, self.cfg, self.cache, self.ex)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    old, D.BACKBONE_WEIGHTS = D.BACKBONE_WEIGHTS, None
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("pipe")
    data, art = root / "data", root / "art"
    _dataset(data, "nut", 24, 0)  # 12 + 6 + 6: both seeds draw every good (pools coincide)
    _dataset(data, "bolt", 28, 500)  # 4 goods unused per seed: seeds differ
    counts = {"train_good": 24, "test_good": 3, "test_defect": 5}
    cfg = write_config(
        root / "mvtec.yaml",
        "mvtec_ad",
        {"nut": counts, "bolt": {**counts, "train_good": 28}},
        {c: {"support": 12, "calib": 6, "eval_normal": 6} for c in ("nut", "bolt")},
    )
    common = ["--dataset", "mvtec_ad", "--data-dir", str(data), "--config", str(cfg)]
    assert cli.main(["splits", *common, "--out-dir", str(art / "splits")]) == 0
    ex = Extractor()
    cache = FeatureCache("patchcore", data_dir=data, features_dir=root / "features",
                         device="cpu", extractor=ex, config={"test": "pipeline"})  # fmt: skip
    e = Env(root, data, art, cfg, cache, ex)
    e.first = e.run()
    yield e
    D.BACKBONE_WEIGHTS = old


def _run_dir(art, setting, seed=S1, cat="nut", scores="scores"):
    return art / scores / "mvtec_ad" / cat / setting / f"seed{seed}"


def _checked(run_dir, art):
    import os

    old = os.environ.get("ARGUS_ARTIFACTS_DIR")
    os.environ["ARGUS_ARTIFACTS_DIR"] = str(art)
    try:
        return check_run(run_dir)
    finally:
        os.environ.pop("ARGUS_ARTIFACTS_DIR") if old is None else os.environ.update(
            ARGUS_ARTIFACTS_DIR=old
        )


def _temp_dirs(root: Path):
    return [p for p in root.rglob("*") if ".tmp-" in p.name or ".old-" in p.name]


# --- End to end ---------------------------------------------------------------------------------


def test_end_to_end_writes_valid_c2_runs(env):
    assert [(r.stage, r.status) for r in env.first] == [
        ("features", "ran"), ("banks", "ran"), ("scores", "ran")]  # fmt: skip
    manifest = splits.read_manifest(splits.manifest_path(env.art, "mvtec_ad", "nut", S1))
    expected = c2.c2_order([r for r in manifest if r["role"] != "support"])
    for s in SETTINGS:
        run = _run_dir(env.art, s)
        assert _checked(run, env.art) == []
        info = json.loads((run / "run.json").read_text())
        bank = json.loads((B.bank_dir(env.art, {**info, "setting": s}) / "bank.json").read_text())
        assert info["config_hash"] == bank["config_hash"]
        assert info["coreset_size"] == bank["coreset_size"] and info["setting"] == s
        assert info["split_manifest"] == f"splits/mvtec_ad/nut/seed{S1}.csv"
        assert info["ms_per_image"] > 0 and info["device"] == "cpu"
        assert info["pipeline"]["rule1_max_rel"] <= 1e-4
        assert info["pipeline"]["rule1_max_abs"] == 0  # same backbone and device: exact
        assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?|unknown", info["git_commit"])
        df = pq.read_table(run / "scores.parquet").to_pandas()
        assert list(df.image_id) == [r["image_id"] for r in expected]
        assert list(df.role) == [r["role"] for r in expected] and len(df) == 20
        hm = np.load(run / df.heatmap_path[0])
        assert hm.dtype == np.float16 and hm.shape == (224, 224)
    m10 = json.loads((_run_dir(env.art, "m10") / "run.json").read_text())
    assert m10["coreset_size"] == 940 == int(0.1 * 12 * 784)  # int() rounding (A2.3)
    assert m10["coreset_fraction"] == 940 / (12 * 784) and m10["setup_s"] > 0


def test_report_reads_the_runs_unchanged(env, tmp_path):
    e = env.copy(tmp_path)
    out = build_report(e.art, "mvtec_ad", "nut", alpha=0.5, delta=0.05)
    table = pd.read_csv(out)
    assert set(table.setting) == set(SETTINGS)


def test_scores_match_the_detector(env):
    # C3 rule 1 on every scored row, not just the timing ones.
    run = _run_dir(env.art, "m1")
    df = pq.read_table(run / "scores.parquet").to_pandas()
    info = {"dataset": "mvtec_ad", "category": "nut", "setting": "m1", "seed": S1}
    det = D.load_detector(B.bank_dir(env.art, info), device="cpu")
    images = [Image.open(env.data / f"{i}.png") for i in df.image_id]
    scores, maps = det.score_batch(images)
    np.testing.assert_allclose(scores, df.score.to_numpy(), rtol=1e-4, atol=1e-5)
    stored = np.load(run / df.heatmap_path[3]).astype(np.float32)
    np.testing.assert_allclose(maps[3], stored, rtol=2**-10)  # within one float16 step


# --- Caching ------------------------------------------------------------------------------------


def test_rerun_skips_everything(env, monkeypatch):
    calls = {"greedy": 0, "score": 0}
    real_g, real_s = B.greedy_coreset, stages.score_images

    def greedy(*a, **k):
        calls["greedy"] += 1
        return real_g(*a, **k)

    def score(*a, **k):
        calls["score"] += 1
        return real_s(*a, **k)

    monkeypatch.setattr(B, "greedy_coreset", greedy)
    monkeypatch.setattr(stages, "score_images", score)
    monkeypatch.setattr(D, "score_images", score)
    images = env.ex.images
    mtimes = {s: (_run_dir(env.art, s) / "scores.parquet").stat().st_mtime_ns for s in SETTINGS}
    t0 = time.perf_counter()
    res = env.run()
    took = time.perf_counter() - t0
    assert [r.status for r in res] == ["done", "done", "done"]
    assert env.ex.images == images and calls == {"greedy": 0, "score": 0}
    assert {s: (_run_dir(env.art, s) / "scores.parquet").stat().st_mtime_ns
            for s in SETTINGS} == mtimes  # fmt: skip
    assert took < 2.0, took


def test_changing_only_the_seed_reuses_features(env):
    images = env.ex.images
    res = env.run(seeds=[S2], stages=["features"])
    assert res[0].status == "done" and env.ex.images == images  # nut: same pool, 0 computed

    def union(seed):
        rows = splits.read_manifest(splits.manifest_path(env.art, "mvtec_ad", "bolt", seed))
        return {r["image_id"] for r in rows}

    env.run(categories=["bolt"], stages=["features"])
    res = env.run(categories=["bolt"], seeds=[S2], stages=["features"])
    new = len(union(S2) - union(S1))
    assert new > 0 and res[0].detail["computed"] == new


def test_force_is_byte_identical_and_thresholds_survive(env, tmp_path):
    e = env.copy(tmp_path)
    run = _run_dir(e.art, "m10")
    calib = pq.read_table(run / "scores.parquet").to_pandas().query("role == 'calib'").score
    save_threshold(fit_threshold(calib.to_numpy(), 0.5, 0.05), run)
    before = (run / "scores.parquet").read_bytes()
    res = e.run(stages=["scores"], force=True)
    assert res[-1].status == "ran"
    assert (run / "scores.parquet").read_bytes() == before
    assert (run / "thresholds").is_dir() and load_threshold(run, 0.5, 0.05).alpha == 0.5
    assert _temp_dirs(e.art) == []


def test_changed_key_is_refused_then_forced(env, tmp_path):
    e = env.copy(tmp_path)
    run = _run_dir(e.art, "aso")
    calib = pq.read_table(run / "scores.parquet").to_pandas().query("role == 'calib'").score
    save_threshold(fit_threshold(calib.to_numpy(), 0.5, 0.05), run)
    lines = []
    e.run(overrides={"scoring": {"reweight_b": 2}}, dry_run=True, echo=lines.append)
    words = {ln.split()[1]: ln.split()[2] for ln in lines[1:]}
    assert words == {"features": "done", "banks": "done", "scores": "run"}
    res = e.run(overrides={"scoring": {"reweight_b": 2}})
    assert res[-1].status == "failed" and "FileExistsError" in res[-1].error
    assert load_threshold(run, 0.5, 0.05)  # nothing replaced
    res = e.run(overrides={"scoring": {"reweight_b": 2}}, stages=["scores"], force=True)
    assert res[-1].status == "ran"
    info = json.loads((run / "run.json").read_text())
    assert info["pipeline"]["scoring"]["reweight_b"] == 2
    with pytest.raises(ValueError, match="stale"):
        load_threshold(run, 0.5, 0.05)


def test_failed_replacement_leaves_the_old_folder(env, tmp_path, monkeypatch):
    e = env.copy(tmp_path)
    run = _run_dir(e.art, "m1")
    before = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}

    def boom(info):
        raise OSError("disk full while writing run.json")

    monkeypatch.setattr(c2, "_run_json_text", boom)
    res = e.run(stages=["scores"], settings=["m1"], force=True)
    assert res[-1].status == "failed" and "disk full" in res[-1].error
    assert {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()} == before
    assert _temp_dirs(e.art) == []


def test_rule1_guard_publishes_nothing(env, tmp_path, monkeypatch):
    real = stages.score_images

    def off(*a, **k):
        s, m = real(*a, **k)
        return s * 1.01, m

    monkeypatch.setattr(stages, "score_images", off)
    scratch = tmp_path / "scores"
    res = env.run(stages=["scores"], settings=["m1"], scores_dir=scratch)
    assert res[-1].status == "failed" and "rule 1" in res[-1].error
    assert not any(p.is_file() for p in scratch.rglob("*")) if scratch.exists() else True
    assert _temp_dirs(tmp_path) == []


def test_ms_per_image_excludes_warmup_and_preprocessing(env, tmp_path, monkeypatch):
    events = []

    def clock():
        n = sum(e == "clock" for e in events)
        events.append("clock")
        image = n // 2
        # start at 10 s per image; warm-up images take 1,000 s, the rest 2 ms
        return 10.0 * image + (0 if n % 2 == 0 else (1000.0 if image < 2 else 0.002))

    real_load = stages.load_image

    def load(*a, **k):
        events.append("load")
        return real_load(*a, **k)

    monkeypatch.setattr(stages, "_clock", clock)
    monkeypatch.setattr(stages, "load_image", load)
    res = env.run(stages=["scores"], settings=["m1"], scores_dir=tmp_path / "scores")
    assert res[-1].status == "ran"
    info = json.loads((_run_dir(tmp_path, "m1") / "run.json").read_text())
    assert info["ms_per_image"] == pytest.approx(2.0)  # warm-up (1,000 s) excluded
    assert events.count("clock") == 2 * 5 and events.count("load") == 5
    assert events.index("clock") > max(i for i, e in enumerate(events) if e == "load")


# --- CLI ----------------------------------------------------------------------------------------


def _cli(env, art, *extra):
    return ["run", str(EXP), "--dataset", "mvtec_ad", "--category", "nut", "--config",
            str(env.cfg), "--artifacts", str(art), "--data-dir", str(env.data),
            "--device", "cpu", *extra]  # fmt: skip


def test_cli_dry_run_writes_nothing(env, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_feature_cache", lambda preset, args, data_dir: env.cache)
    e = env.copy(tmp_path)
    shutil.rmtree(e.art / "scores")
    before = sorted(p for p in e.art.rglob("*"))
    capsys.readouterr()
    assert cli.main(_cli(env, e.art, "--seeds", str(S1), "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "features done" in out and "banks    done" in out and "scores   run" in out
    assert "(dry run)" in out and sorted(p for p in e.art.rglob("*")) == before


def test_cli_rejects_index_seeds(env, tmp_path, capsys):
    assert cli.main(_cli(env, tmp_path, "--seeds", "1")) == 2
    err = capsys.readouterr().err
    assert "real values" in err and "20260801" in err


def test_cli_run_skips_a_finished_config(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_feature_cache", lambda preset, args, data_dir: env.cache)
    capsys.readouterr()
    assert cli.main(_cli(env, env.art, "--seeds", str(S1))) == 0
    out = capsys.readouterr().out
    assert "3 stage(s): 3 done" in out


def test_git_commit_never_fails(monkeypatch):
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?|unknown", stages.git_commit())

    def missing(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(stages.subprocess, "run", missing)
    assert stages.git_commit() == "unknown"


def test_stage_keys_are_hex(env):
    spec = stages.RunSpec(
        dataset="mvtec_ad", category="nut", seed=S1,
        cfg=C.load_run_config(EXP, "mvtec_ad", OVERRIDES, dataset_config=env.cfg),
        artifacts=env.art, scores_root=env.art / "scores", data_dir=env.data, cache=env.cache,
        manifest=splits.manifest_path(env.art, "mvtec_ad", "nut", S1),
    )  # fmt: skip
    keys = stages.ScoresStage().keys(spec)
    assert len(set(keys.values())) == 4
    info = json.loads((_run_dir(env.art, "m10") / "run.json").read_text())
    assert info["pipeline"]["stage_key"] == keys["m10"]
    assert (
        info["pipeline"]["manifest_sha256"]
        == hashlib.sha256(spec.manifest.read_bytes()).hexdigest()
    )
