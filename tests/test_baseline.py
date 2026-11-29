"""Paper-comparison baseline (A2.7): full-train manifest, baseline root, baseline-report. Tiny fake
MVTec-style data, random-weight backbone, CPU."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from argus import cli
from argus import detector as D
from argus.data import splits
from argus.data.transforms import load_mask, mask_transform
from argus.evaluation import baseline as BL
from argus.evaluation import report
from argus.evaluation.image_metrics import image_auroc
from argus.evaluation.pixel_metrics import pixel_metrics
from argus.evaluation.schema_check import SchemaError, check_run
from argus.features.cache import FeatureCache
from argus.memory import bank as B
from argus.pipeline import runner
from argus.utils import config as C
from tests.conftest import write_config
from tests.test_pipeline import Extractor, _dataset

BASE_EXP = C.REPO_ROOT / "configs" / "experiments" / "baseline.yaml"
SWEEP_EXP = C.REPO_ROOT / "configs" / "experiments" / "memory_sweep.yaml"
S1, S2 = 20260801, 20260802
OVERRIDES = {"device": "cpu", "banks": {"device": "cpu"}, "timing": {"warmup": 2, "images": 3},
             "scoring": {"batch_size": 8}}  # fmt: skip
CACHE_CONFIG = {"test": "baseline"}


class Env:
    pass


@pytest.fixture(scope="module")
def bl(tmp_path_factory):
    old, D.BACKBONE_WEIGHTS = D.BACKBONE_WEIGHTS, None
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("baseline")
    e = Env()
    e.data, e.art = root / "data", root / "art"
    _dataset(e.data, "nut", 16, 0)  # 16 train goods, 3 test goods, 5 masked defects
    counts = {"train_good": 16, "test_good": 3, "test_defect": 5}
    e.cfg = write_config(root / "mvtec.yaml", "mvtec_ad", {"nut": counts},
                         {"nut": {"support": 8, "calib": 4, "eval_normal": 4}})  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ARGUS_ARTIFACTS_DIR", str(e.art))  # the default feature cache: art/features
        mp.delenv("ARGUS_FEATURES_DIR", raising=False)
        common = ["--dataset", "mvtec_ad", "--data-dir", str(e.data), "--config", str(e.cfg)]
        assert cli.main(["splits", *common, "--seeds", str(S1)]) == 0
        e.ex = Extractor()
        e.cache = FeatureCache("patchcore", data_dir=e.data, device="cpu", extractor=e.ex,
                               config=CACHE_CONFIG)  # fmt: skip
        kw = dict(artifacts=e.art, data_dir=e.data, cache=e.cache, dataset_config=e.cfg,
                  echo=lambda m: None, categories=["nut"])  # fmt: skip
        # The C1 study run first (it caches every image), then the baseline as in §5.
        e.c1 = runner.run(SWEEP_EXP, "mvtec_ad", seeds=[S1], settings=["m10"],
                          overrides=OVERRIDES, **kw)  # fmt: skip
        e.computed_before = e.ex.images
        e.first = runner.run(BASE_EXP, "mvtec_ad", seeds=[S1], overrides=OVERRIDES, **kw)
        e.second = runner.run(BASE_EXP, "mvtec_ad", seeds=[S2], settings=["m10"],
                              overrides=OVERRIDES, **kw)  # fmt: skip
        e.computed_after = e.ex.images
        yield e
    D.BACKBONE_WEIGHTS = old


def _copy(bl, tmp_path) -> Path:
    art = tmp_path / "art"
    shutil.copytree(bl.art, art)
    return art


def _baseline_runs(art):
    return sorted((art / "baseline" / "scores" / "mvtec_ad" / "nut").glob("*/seed*"))


# --- The full-train manifest --------------------------------------------------------------------


def test_full_train_manifest_roles_and_format(bl):
    rows = splits.make_full_train("mvtec_ad", "nut", data_dir=bl.data, config_path=bl.cfg)
    records = splits.list_images("mvtec_ad", "nut", bl.data, bl.cfg)
    assert {r["image_id"] for r in rows if r["role"] == "support"} == {
        r.image_id for r in records if r.pool == "normal"}  # fmt: skip
    assert {r["image_id"] for r in rows if r["role"] == "test"} == {
        r.image_id for r in records if r.pool == "test"}  # fmt: skip
    assert splits.role_counts(rows) == {"support": 16, "calib": 0, "eval_normal": 0, "test": 8}
    assert splits.check_full_train_manifest(rows, dataset="mvtec_ad", category="nut",
                                            data_dir=bl.data, config_path=bl.cfg) == []  # fmt: skip
    files = [splits.manifest_path(bl.art / "baseline", "mvtec_ad", "nut", s) for s in (S1, S2)]
    content = files[0].read_bytes()
    assert content == splits.manifest_bytes(rows) == files[1].read_bytes()  # every seed alike
    assert content.startswith(b"image_id,path,role,label,defect_type,mask_path\n")
    assert b"\r" not in content and not content.startswith(b"\xef\xbb\xbf")
    assert splits.read_manifest(files[0]) == rows  # labels and masks copied unchanged
    defects = [r for r in rows if r["label"] == 1]
    assert defects and all(r["mask_path"].endswith("_mask.png") for r in defects)


def test_check_full_train_manifest_finds_problems(bl):
    rows = splits.make_full_train("mvtec_ad", "nut", data_dir=bl.data, config_path=bl.cfg)
    kw = dict(dataset="mvtec_ad", category="nut", data_dir=bl.data, config_path=bl.cfg)
    assert "missing" in splits.check_full_train_manifest(rows[1:], **kw)[0]
    calib = [dict(r, role="calib") if i == 0 else r for i, r in enumerate(rows)]
    assert "expected support" in splits.check_full_train_manifest(calib, **kw)[0]
    no_mask = [dict(r, mask_path="") if r["label"] == 1 else r for r in rows]
    assert "differ" in splits.check_full_train_manifest(no_mask, **kw)[0]
    assert "sorted" in splits.check_full_train_manifest(rows[::-1], **kw)[-1]


def test_a_different_manifest_is_refused_without_force(bl, tmp_path):
    art = _copy(bl, tmp_path)
    path = splits.manifest_path(art / "baseline", "mvtec_ad", "nut", S1)
    good = path.read_bytes()
    cfg = C.load_run_config(BASE_EXP, "mvtec_ad", OVERRIDES, dataset_config=bl.cfg)
    kw = dict(data_dir=bl.data, dataset_config=bl.cfg)
    assert runner.prepare_manifest(cfg, art / "baseline", "mvtec_ad", "nut", S1, **kw)[2] == (
        "unchanged")  # fmt: skip
    path.write_bytes(good.rsplit(b"\n", 2)[0] + b"\n")  # one test row dropped
    with pytest.raises(FileExistsError, match="--force"):
        runner.prepare_manifest(cfg, art / "baseline", "mvtec_ad", "nut", S1, **kw)
    results = runner.run(BASE_EXP, "mvtec_ad", ["nut"], [S1], overrides=OVERRIDES,
                         artifacts=art, data_dir=bl.data, cache=bl.cache,
                         dataset_config=bl.cfg, echo=lambda m: None)  # fmt: skip
    assert [(r.stage, r.status) for r in results] == [("manifest", "failed")]
    out = runner.prepare_manifest(cfg, art / "baseline", "mvtec_ad", "nut", S1, force=True, **kw)
    assert out[2] == "overwritten (--force)" and path.read_bytes() == good


def test_full_train_is_mvtec_only():
    with pytest.raises(ValueError, match="full_train"):
        C.load_run_config(BASE_EXP, "isp_ad")
    cfg = C.load_run_config(BASE_EXP, "mvtec_ad")
    assert cfg["split"] == "full_train" and cfg["settings"] == ["m10", "m100"]
    assert cfg["outputs"] == {"root": "baseline", "scores": "scores"}
    assert C.load_run_config(SWEEP_EXP, "mvtec_ad")["outputs"]["root"] == ""


@pytest.mark.parametrize("root", ["/tmp/x", "../x", "baseline/../../x", 3])
def test_outputs_root_must_be_relative(root):
    with pytest.raises(ValueError, match="outputs.root"):
        C.load_run_config(BASE_EXP, "mvtec_ad", {"outputs": {"root": root}})


# --- The baseline root --------------------------------------------------------------------------


def test_baseline_writes_only_under_its_root_and_reuses_the_cache(bl):
    assert [(r.stage, r.status) for r in bl.first] == [
        ("features", "done"), ("banks", "ran"), ("scores", "ran")]  # fmt: skip
    assert [(r.stage, r.status) for r in bl.second] == [
        ("features", "done"), ("banks", "ran"), ("scores", "ran")]  # fmt: skip
    assert bl.computed_after == bl.computed_before  # 0 images computed for the baseline
    assert bl.cache.root.parent == bl.art / "features"  # the default, shared cache
    assert sorted(p.name for p in (bl.art / "baseline").iterdir()) == ["banks", "scores", "splits"]
    assert not (bl.art / "baseline" / "features").exists()
    assert sorted(p.name for p in bl.art.iterdir()) == [
        "banks", "baseline", "features", "scores", "splits"]  # fmt: skip
    runs = [p.relative_to(bl.art / "baseline").as_posix() for p in _baseline_runs(bl.art)]
    assert runs == ["scores/mvtec_ad/nut/m10/seed20260801", "scores/mvtec_ad/nut/m10/seed20260802",
                    "scores/mvtec_ad/nut/m100/seed20260801"]  # fmt: skip
    for s in B.SETTINGS:  # the banks stage always builds the set of four
        assert (bl.art / "baseline/banks/mvtec_ad/nut" / s / f"seed{S1}" / "bank.json").is_file()


def test_check_run_passes_with_and_without_the_env(bl, monkeypatch):
    for run in _baseline_runs(bl.art):
        info = json.loads((run / "run.json").read_text())
        assert info["split_manifest"] == f"splits/mvtec_ad/nut/seed{info['seed']}.csv"
        df = pq.read_table(run / "scores.parquet").to_pandas()
        assert set(df.role) == {"test"} and len(df) == 8
        monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(bl.art / "baseline"))
        assert check_run(run) == []
        monkeypatch.delenv("ARGUS_ARTIFACTS_DIR")
        assert check_run(run) == []  # parents[4] is artifacts/baseline
        monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(bl.art))  # the C1 manifest: wrong rows
        assert check_run(run) != []


def test_find_runs_cannot_see_the_baseline(bl):
    found = report.find_runs(bl.art, "mvtec_ad", "nut")
    assert [p.relative_to(bl.art).as_posix() for p in found] == [
        "scores/mvtec_ad/nut/m10/seed20260801"]  # only the C1 study run  # fmt: skip
    assert not any("baseline" in p.parts for p in found)


def test_keys_stay_apart_and_both_runs_stay_intact(bl, monkeypatch):
    c1_run = bl.art / "scores/mvtec_ad/nut/m10" / f"seed{S1}"
    base_run = bl.art / "baseline/scores/mvtec_ad/nut/m10" / f"seed{S1}"
    info = {"dataset": "mvtec_ad", "category": "nut", "setting": "m10", "seed": S1}
    c1_bank = json.loads((B.bank_dir(bl.art, info) / "bank.json").read_text())
    base_bank = json.loads((B.bank_dir(bl.art / "baseline", info) / "bank.json").read_text())
    assert c1_bank["config_hash"] != base_bank["config_hash"]
    assert c1_bank["coreset_size"] == int(0.1 * 8 * 784)
    assert base_bank["coreset_size"] == int(0.1 * 16 * 784)
    c1, base = (json.loads((r / "run.json").read_text()) for r in (c1_run, base_run))
    assert c1["config_hash"] == c1_bank["config_hash"]
    assert base["config_hash"] == base_bank["config_hash"]
    assert c1["pipeline"]["stage_key"] != base["pipeline"]["stage_key"]
    assert c1["pipeline"]["manifest_sha256"] != base["pipeline"]["manifest_sha256"]
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(bl.art))
    assert check_run(c1_run) == []
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(bl.art / "baseline"))
    assert check_run(base_run) == []


def test_cli_baseline_run_uses_the_default_cache(bl, tmp_path, monkeypatch, capsys):
    art = _copy(bl, tmp_path)
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(art))
    monkeypatch.delenv("ARGUS_FEATURES_DIR", raising=False)
    roots = []

    def feature_cache(preset, args, data_dir):
        cache = FeatureCache(preset, data_dir=data_dir, features_dir=args.features_dir,
                             device="cpu", extractor=bl.ex, config=CACHE_CONFIG)  # fmt: skip
        roots.append(cache.root)
        return cache

    monkeypatch.setattr(cli, "_feature_cache", feature_cache)
    capsys.readouterr()
    argv = ["run", str(BASE_EXP), "--dataset", "mvtec_ad", "--category", "nut", "--config",
            str(bl.cfg), "--artifacts", str(art), "--data-dir", str(bl.data), "--device",
            "cpu", "--seeds", str(S1)]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert roots == [art / "features" / bl.cache.root.name]
    assert "manifest unchanged" in out and "3 stage(s): 3 done" in out
    assert not (art / "baseline" / "features").exists()


def test_dry_run_writes_no_manifest(bl, tmp_path):
    art = _copy(bl, tmp_path)
    shutil.rmtree(art / "baseline")
    before = sorted(art.rglob("*"))
    lines = []
    results = runner.run(BASE_EXP, "mvtec_ad", ["nut"], [S1], overrides=OVERRIDES,
                         artifacts=art, data_dir=bl.data, cache=bl.cache, dry_run=True,
                         dataset_config=bl.cfg, echo=lines.append)  # fmt: skip
    assert [(r.stage, r.status) for r in results] == [("features", "planned"),
                                                      ("banks", "planned"),
                                                      ("scores", "planned")]  # fmt: skip
    assert any("manifest would be written" in m for m in lines)
    assert any("features done" in m for m in lines) and sorted(art.rglob("*")) == before


# --- baseline-report ----------------------------------------------------------------------------


def _by_hand(run, data):
    df = pq.read_table(run / "scores.parquet").to_pandas()
    test = df[df.role == "test"]
    to_mask = mask_transform("patchcore")

    def pairs(rows):
        for r in rows.itertuples():
            h = np.load(run / r.heatmap_path)
            m = to_mask(load_mask(data, r.mask_path)) if r.label else np.zeros(h.shape, bool)
            yield h, m

    return {
        "image_auroc": image_auroc(test.score.to_numpy(), test.label.to_numpy()),
        **dict(zip(("pixel_auroc", "pro"), pixel_metrics(pairs(test)), strict=True)),
        **dict(
            zip(
                ("anomaly_pixel_auroc", "anomaly_pro"),
                pixel_metrics(pairs(test[test.label == 1])),
                strict=True,
            )
        ),  # fmt: skip
    }


def test_baseline_report_metrics_and_table(bl, tmp_path, monkeypatch):
    art = _copy(bl, tmp_path)
    monkeypatch.delenv("ARGUS_ARTIFACTS_DIR")
    ref = {"image_auroc": 0.95, "pixel_auroc": 0.98, "pro": 0.6, "anomaly_pixel_auroc": 0.97,
           "anomaly_pro": 0.9}  # fmt: skip
    monkeypatch.setitem(BL.REFERENCES["official"], "nut", ref)
    monkeypatch.setitem(BL.REFERENCES["aso"], "nut", {"image_auroc": 1.0, "pixel_auroc": 0.988,
                                                      "anomaly_pro": 0.981})  # fmt: skip
    md = BL.build_baseline_report(art, ["nut"], bl.data)
    per_run = pd.read_csv(md.parent / "baseline.csv")
    assert len(per_run) == 3 and set(per_run.setting) == {"m10", "m100"}
    for row in per_run.itertuples():
        run = art / "baseline/scores/mvtec_ad/nut" / row.setting / f"seed{row.seed}"
        want = _by_hand(run, bl.data)
        for m in BL.METRICS:
            assert getattr(row, m) == pytest.approx(want[m], abs=1e-12), (row.setting, m)
        assert row.test_images == 8 and row.defect_images == 5
    summary = pd.read_csv(md.parent / "baseline_summary.csv")
    m10 = summary[summary.setting == "m10"].iloc[0]
    assert m10.seeds == 2
    assert m10.image_auroc == pytest.approx(per_run[per_run.setting == "m10"].image_auroc.mean())
    text = md.read_text()
    delta = m10.image_auroc - 0.95
    assert "protocol rule 6" in text and "Official PatchCore WR50, 10%" in text
    assert "ASO paper, 10% baseline, WRN-101" in text and "PatchCore paper" in text
    assert f"{delta:+.4f}" in text and "fcaa92f" in text and "Table 1" in text
    assert m10.image_auroc == 1.0 and "**EXPLAIN**" in text and m10.verdict == "EXPLAIN"
    assert pd.isna(summary[summary.setting == "m100"].verdict.iloc[0])  # m10 is the check


def test_verdict_band():
    summary = pd.DataFrame({"category": ["screw"] * 2, "setting": ["m10", "m100"],
                            "image_auroc": [0.9816, 0.9861]})  # fmt: skip
    status, delta = BL.verdict("screw", summary)
    assert status == "PASS" and delta == pytest.approx(0.9816 - 0.9877023980323837)
    summary.loc[0, "image_auroc"] = 0.9776
    assert BL.verdict("screw", summary)[0] == "EXPLAIN"  # 1.01 points below
    assert BL.verdict("bolt", summary) == ("n/a", pytest.approx(float("nan"), nan_ok=True))


def test_baseline_report_refuses_a_bad_folder(bl, tmp_path):
    art = _copy(bl, tmp_path)
    run = _baseline_runs(art)[0]
    next((run / "heatmaps").rglob("*.npy")).unlink()
    with pytest.raises(SchemaError, match="heatmap missing"):
        BL.build_baseline_report(art, ["nut"], bl.data)


def test_cli_baseline_report(bl, tmp_path, capsys):
    art = _copy(bl, tmp_path)
    argv = ["baseline-report", "--dataset", "mvtec_ad", "--category", "nut", "--artifacts",
            str(art), "--data-dir", str(bl.data), "--config", str(bl.cfg)]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "Baseline check (A2.7)" in out and (art / "baseline/results/baseline.md").is_file()
    assert not (art / "results").exists()  # nothing next to the study's results
    assert cli.main([*argv[:3], "--category", "bolt", *argv[5:]]) == 1  # no runs


def test_references_are_the_published_numbers():
    off = BL.REFERENCES["official"]
    assert round(off["hazelnut"]["image_auroc"], 5) == 1.0
    assert [round(off["hazelnut"][m], 5) for m in BL.METRICS] == [
        1.0, 0.98677, 0.59115, 0.97913, 0.92895]  # fmt: skip
    assert [round(off["screw"][m], 5) for m in BL.METRICS] == [
        0.9877, 0.99525, 0.73257, 0.99383, 0.98496]  # fmt: skip
    assert BL.REFERENCES["aso"]["screw"] == {"image_auroc": 0.987, "pixel_auroc": 0.994,
                                             "anomaly_pro": 0.992}  # fmt: skip
    assert BL.REFERENCES["patchcore_paper"]["mean"]["image_auroc"] == 0.990


def test_runner_default_cache_is_the_shared_one(bl, tmp_path, monkeypatch):
    # No injected cache: run() builds its own through make_cache, which must not follow the
    # baseline root. A dry run never extracts, so the real (unloaded) backbone config is fine.
    art = _copy(bl, tmp_path)
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(art))
    monkeypatch.delenv("ARGUS_FEATURES_DIR", raising=False)
    made, real = [], runner.make_cache
    monkeypatch.setattr(
        runner, "make_cache", lambda *a, **k: made.append(real(*a, **k)) or made[-1]
    )
    kw = dict(artifacts=art, data_dir=bl.data, dataset_config=bl.cfg, echo=lambda m: None)
    runner.run(BASE_EXP, "mvtec_ad", ["nut"], [S1], overrides=OVERRIDES, dry_run=True, **kw)
    assert [c.root.parent for c in made] == [art / "features"]
    assert not (art / "baseline" / "features").exists()
