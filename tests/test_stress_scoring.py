"""P3.4 on a real C3 bank built from fake images (random weights, CPU)."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from argus import detector as det_module
from argus.cli import main
from argus.data.transforms import image_transform
from argus.evaluation.fake_scores import write_fake_run
from argus.evaluation.report import calibrate
from argus.evaluation.schema_check import check_run
from argus.features.patch_features import patch_features
from argus.memory.bank import build_banks, save_banks
from argus.stress.analysis import build_stress_report, clean_run_of
from argus.stress.perturbations import perturb
from argus.stress.scoring import stress_dir, stress_one

SEED = 20260801
SMALL = dict(n_support=4, n_calib=60, n_eval_normal=6, n_test_good=2, n_test_defect=4)


def _img(i):
    rng = np.random.default_rng(i)
    return Image.fromarray(
        np.kron(rng.normal(128, 12, (16, 16, 3)), np.ones((16, 16, 1)))
        .clip(0, 255)
        .astype(np.uint8)
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(det_module, "BACKBONE_WEIGHTS", None)
    torch.manual_seed(0)
    art, data = tmp_path / "art", tmp_path / "data"
    net = det_module._backbone(None, "cpu")
    t = image_transform("patchcore")
    feats, _ = patch_features(net, torch.stack([t(_img(s)) for s in range(3)]))
    banks, coreset = build_banks(
        feats.reshape(-1, feats.shape[-1]).numpy(),
        dataset="mvtec_ad", category="hazelnut", seed=SEED, preprocess="patchcore",
    )  # fmt: skip
    bank = save_banks(banks, coreset, art)["m10"]
    run = write_fake_run(art, setting="m10", seed=SEED, **SMALL)
    info = json.loads((run / "run.json").read_text())
    info["config_hash"] = json.loads((bank / "bank.json").read_text())["config_hash"]
    (run / "run.json").write_text(json.dumps(info))
    for i, line in enumerate((art / info["split_manifest"]).read_text().splitlines()[1:]):
        path = data / line.split(",")[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        _img(100 + i).save(path)
    monkeypatch.setenv("ARGUS_ARTIFACTS_DIR", str(art))
    return art, data, run, bank


def test_writes_valid_stress_folders_scored_by_the_bank(setup):
    art, data, run, bank = setup
    out = stress_one(run, artifacts=art, data_dir=data, perturbations=["blur"], device="cpu")
    assert [p.parts[-6:-4] for p in out] == [("blur", str(s)) for s in range(1, 6)]
    for p in out:
        assert (
            check_run(p) == [] and clean_run_of(p) == run and stress_dir(run, "blur", 1) == out[0]
        )
        assert not (p / "thresholds").exists()
    rows = pq.read_table(out[2] / "scores.parquet").to_pandas()
    assert set(rows.role) == {"eval_normal", "test"} and len(rows) == 12
    # the score is the bank's score of the perturbed image (C3)
    first = rows.iloc[0]
    path = data / f"{first.image_id}.png"
    det = det_module.load_detector(bank, device="cpu")
    want = det.score(perturb(Image.open(path).convert("RGB"), "blur", 3))[0]
    assert first.score == pytest.approx(want, rel=1e-4)
    info = json.loads((out[2] / "run.json").read_text())
    assert (info["perturbation"], info["severity"]) == ("blur", 3)
    assert info["config_hash"] == json.loads((run / "run.json").read_text())["config_hash"]


def test_done_folders_are_skipped_and_analysis_reads_them(setup):
    art, data, run, _ = setup
    assert (
        len(stress_one(run, artifacts=art, data_dir=data, perturbations=["jpeg"], device="cpu"))
        == 5
    )
    assert stress_one(run, artifacts=art, data_dir=data, perturbations=["jpeg"], device="cpu") == []
    calibrate(run, 0.1, 0.05)
    assert build_stress_report(art, "mvtec_ad", "hazelnut", 0.1, 0.05).exists()


def test_cli(setup):
    art, data, run, _ = setup
    args = ["stress-run", "--dataset", "mvtec_ad", "--perturbations", "contrast", "--device", "cpu"]
    assert main(args + ["--artifacts", str(art), "--data-dir", str(data)]) == 0
    assert check_run(stress_dir(run, "contrast", 5)) == []
    assert main(args + ["--artifacts", str(art), "--category", "screw"]) == 1


def test_refuses_a_bank_that_did_not_make_the_clean_scores(setup):
    art, data, run, _ = setup
    info = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps(info | {"config_hash": "000000000000"}))
    with pytest.raises(ValueError, match="config_hash"):
        stress_one(run, artifacts=art, data_dir=data, perturbations=["blur"], device="cpu")
