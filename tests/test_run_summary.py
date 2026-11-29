"""argus run-summary (A3.1): costs from run.json only, never a score."""

import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from argus import cli
from argus.evaluation.fake_scores import write_fake_run
from argus.evaluation.report import SETTING_ORDER
from argus.pipeline import summary as S

SEEDS = (20260801, 20260802, 20260803)
CATS = {"hazelnut": dict(n_calib=10, n_eval_normal=6, n_test_good=4, n_test_defect=5),
        "screw": dict(n_calib=10, n_eval_normal=4, n_test_good=4, n_test_defect=6)}  # fmt: skip
ASO_K = {20260801: 2501, 20260802: 2267, 20260803: 2319}


@pytest.fixture
def art(tmp_path):
    """2 categories x 4 settings x 3 seeds of fake runs, with per-seed costs set by hand."""
    for cat, sizes in CATS.items():
        for setting in ("aso", "m1", "m100", "m10"):  # written out of order on purpose
            for i, seed in enumerate(SEEDS):
                run = write_fake_run(tmp_path, dataset="mvtec_ad", category=cat, setting=setting,
                                     seed=seed, input_size=(8, 8), **sizes)  # fmt: skip
                info = json.loads((run / "run.json").read_text())
                info["ms_per_image"] = 40.0 + 10 * i + (100 if setting == "m100" else 0)
                info["device"], info["git_commit"] = "mps", f"{'ab' if i else 'cd'}12345fff"
                if setting == "aso":
                    info["coreset_size"] = ASO_K[seed]
                    info["coreset_fraction"] = ASO_K[seed] / 156_800
                    info["bank_mb"] = ASO_K[seed] * 1024 * 4 / 2**20
                    info["setup_s"] = 3.0 + i
                (run / "run.json").write_text(json.dumps(info))
    return tmp_path


def test_rows_order_and_aggregates(art):
    df = S.run_summary(art / "scores", "mvtec_ad")
    assert list(zip(df.category, df.setting, strict=True)) == [
        (c, s) for c in ("hazelnut", "screw") for s in SETTING_ORDER]  # fmt: skip
    assert (df.seeds == 3).all() and (df.devices == "mps").all()
    assert (df.commits == "ab12345, cd12345").all()
    aso = df[(df.category == "hazelnut") & (df.setting == "aso")].iloc[0]
    assert aso.coreset_size_per_seed == "2501 / 2267 / 2319"
    assert aso.seed_values == "20260801 / 20260802 / 20260803"
    assert aso.coreset_size == pytest.approx((2501 + 2267 + 2319) / 3)
    assert aso.coreset_fraction == pytest.approx((2501 + 2267 + 2319) / 3 / 156_800)
    assert aso.coreset_fraction_min == pytest.approx(2267 / 156_800)
    assert aso.coreset_fraction_max == pytest.approx(2501 / 156_800)
    assert aso.bank_mb == pytest.approx((2501 + 2267 + 2319) / 3 * 4096 / 2**20)
    assert aso.setup_s == pytest.approx(4.0)
    assert (aso.ms_per_image, aso.ms_per_image_min, aso.ms_per_image_max) == (50.0, 40.0, 60.0)
    m100 = df[(df.category == "screw") & (df.setting == "m100")].iloc[0]
    assert m100.ms_per_image == 150.0 and m100.setup_s == 0.0
    infos = [json.loads(p.read_text()) for p in (art / "scores/mvtec_ad/screw/m100").glob(
        "seed*/run.json")]  # fmt: skip
    assert m100.bank_mb == pytest.approx(sum(i["bank_mb"] for i in infos) / 3)


def test_rows_come_from_the_footer(art):
    df = S.run_summary(art / "scores", "mvtec_ad")
    for cat, sizes in CATS.items():
        want = sizes["n_calib"] + sizes["n_eval_normal"] + sizes["n_test_good"] + sizes[
            "n_test_defect"]  # fmt: skip
        assert set(df[df.category == cat].rows) == {str(want)}
    run = art / "scores/mvtec_ad/screw/m10/seed20260802"
    assert pq.read_metadata(run / "scores.parquet").num_rows == 24


def test_no_score_is_read(art, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a score was read")

    monkeypatch.setattr(pq, "read_table", boom)
    monkeypatch.setattr(pq, "ParquetFile", boom)
    monkeypatch.setattr(pd, "read_parquet", boom)
    df = S.run_summary(art / "scores", "mvtec_ad", ["screw"])
    assert len(df) == 4 and set(df.category) == {"screw"}


def test_bad_run_json_raises_and_names_the_file(art):
    path = art / "scores/mvtec_ad/hazelnut/m1/seed20260802/run.json"
    info = json.loads(path.read_text())
    del info["bank_mb"]
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=r"m1/seed20260802/run.json.*bank_mb"):
        S.run_summary(art / "scores", "mvtec_ad")
    path.write_text("{not json")
    with pytest.raises(ValueError, match=r"m1/seed20260802/run.json: unreadable"):
        S.run_summary(art / "scores", "mvtec_ad")


def test_disagreeing_runs_raise(art):
    path = art / "scores/mvtec_ad/screw/aso/seed20260803/run.json"
    info = json.loads(path.read_text())
    path.write_text(json.dumps({**info, "setting": "m10"}))
    with pytest.raises(ValueError, match="aso/seed20260803.*'setting': 'm10'"):
        S.run_summary(art / "scores", "mvtec_ad")


def test_mixed_devices_warn(art, capsys):
    path = art / "scores/mvtec_ad/screw/m10/seed20260801/run.json"
    info = json.loads(path.read_text())
    path.write_text(json.dumps({**info, "device": "cpu"}))
    df = S.run_summary(art / "scores", "mvtec_ad")
    assert "several devices ['cpu', 'mps']" in capsys.readouterr().err
    assert df[(df.category == "screw") & (df.setting == "m10")].devices.iloc[0] == "cpu, mps"
    capsys.readouterr()
    S.run_summary(art / "scores", "mvtec_ad", ["hazelnut"])  # one device: quiet
    assert capsys.readouterr().err == ""


def test_nothing_found_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.run_summary(tmp_path / "scores", "mvtec_ad")


def test_cli_prints_and_writes(art, tmp_path, capsys):
    out = tmp_path / "out" / "summary.md"
    argv = ["run-summary", "--dataset", "mvtec_ad", "--scores-dir", str(art / "scores"),
            "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "| hazelnut | aso | 3 | 2,501 / 2,267 / 2,319 |" in text
    assert S.NOTE in text and out.read_text() in text
    lines = [ln for ln in out.read_text().splitlines() if ln.startswith("| ")]
    assert len(lines) == 1 + 8  # header + 2 categories x 4 settings
    assert cli.main(["run-summary", "--dataset", "mvtec_ad", "--category", "bolt",
                     "--scores-dir", str(art / "scores")]) == 1  # fmt: skip
